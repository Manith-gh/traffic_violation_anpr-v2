import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import pipeline as pipeline_module
from config import (
    HELMET_CONF_THRESHOLD,
    HELMET_MODEL_PATH,
    MODEL_IMGSZ,
    TRACKER_CONFIG_PATH,
    TRACKER_LOST_BUFFER,
    VIOLATION_HELMETLESS,
    VIOLATION_PILLION_HELMETLESS,
    VIOLATION_TRIPLE_RIDING,
    VIOLATION_WRONG_WAY,
)
from pipeline import (
    MAX_OCR_FRAMES_PER_TRACKER,
    MIN_TRACK_AGE,
    PERSON_CONF_THRESHOLD,
    PERSON_MIN_MOTORCYCLE_IOA,
    PERSON_NMS_IOU_THRESHOLD,
    TrafficViolationPipeline,
    VIOLATION_STREAK_REQUIRED_FRAMES,
    _count_persons_on_motorcycle,
    _expanded_rider_zone,
    _helmet_violation_allowed,
    _helmet_head_roles,
    _helmet_head_class_ids,
    _is_wrong_way_motion,
    _is_wrong_way_window,
    _load_vehicle_model,
    _no_helmet_class_ids,
    _resize_for_inference,
)


class DetectionRuleTests(unittest.TestCase):
    def test_custom_helmet_class_ids_match_project_weights(self) -> None:
        names = {0: "helmet", 1: "non-helmet"}

        self.assertEqual(HELMET_MODEL_PATH.name, "helmet_model.pt")
        self.assertTrue(HELMET_MODEL_PATH.is_file())
        self.assertEqual(HELMET_CONF_THRESHOLD, 0.28)
        self.assertEqual(_helmet_head_class_ids(names), {0, 1})
        self.assertEqual(_no_helmet_class_ids(names), {1})

    def test_botsort_uses_reid_and_extended_track_buffer(self) -> None:
        with TRACKER_CONFIG_PATH.open(encoding="utf-8") as tracker_file:
            tracker_config = pipeline_module.yaml.safe_load(tracker_file)

        self.assertEqual(tracker_config["tracker_type"], "botsort")
        self.assertEqual(tracker_config["track_buffer"], TRACKER_LOST_BUFFER)
        self.assertEqual(tracker_config["new_track_thresh"], 0.55)
        self.assertEqual(tracker_config["appearance_thresh"], 0.25)
        self.assertEqual(tracker_config["match_thresh"], 0.75)
        self.assertTrue(tracker_config["with_reid"])
        self.assertEqual(tracker_config["model"], "auto")
        self.assertTrue(pipeline_module._tracker_requires_pytorch_for_reid())

    def test_merged_wide_motorcycle_box_is_filtered(self) -> None:
        class FakeBoxes:
            xyxy = torch.tensor(
                [
                    [10.0, 10.0, 210.0, 50.0],
                    [20.0, 20.0, 100.0, 100.0],
                    [30.0, 30.0, 250.0, 60.0],
                ]
            )
            conf = torch.tensor([0.9, 0.9, 0.9])
            cls = torch.tensor([3.0, 3.0, 2.0])
            id = torch.tensor([11.0, 12.0, 13.0])

            def __len__(self) -> int:
                return len(self.xyxy)

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.confidence = 0.25
        boxes, class_ids, tracker_ids = pipeline._tracked_vehicle_arrays(
            SimpleNamespace(boxes=FakeBoxes())
        )

        self.assertEqual(
            boxes.tolist(),
            [[20.0, 20.0, 100.0, 100.0], [30.0, 30.0, 250.0, 60.0]],
        )
        self.assertEqual(class_ids.tolist(), [3, 2])
        self.assertEqual(tracker_ids.tolist(), [12, 13])

    def test_spatial_duplicate_links_switched_track_to_existing_record(self) -> None:
        recent = pipeline_module._RecentViolation(
            violation_type=VIOLATION_HELMETLESS,
            last_frame=1,
            last_cx=100.0,
            last_cy=100.0,
            vx_per_frame=20.0,
            vy_per_frame=0.0,
            track_id=255,
            record_id=51,
            box_width=100.0,
            logged_frame=1,
        )
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.recent_violation_memory = [recent]
        pipeline.linked_track_violations = {}
        pipeline.session_violation_keys = set()
        pipeline.track_motion = {}
        pipeline.frame_number = 2

        # The record was last seen at x=100 moving right; one frame later the
        # same bike is expected near x=120, so a box centred on 120 matches.
        duplicate = pipeline._find_recent_spatial_duplicate(
            VIOLATION_HELMETLESS, np.array([70.0, 50.0, 170.0, 150.0])
        )
        self.assertIs(duplicate, recent)
        pipeline._link_duplicate_track(311, VIOLATION_HELMETLESS, recent)

        self.assertEqual(
            pipeline.linked_track_violations[(311, VIOLATION_HELMETLESS)], 51
        )
        self.assertIn((311, VIOLATION_HELMETLESS), pipeline.session_violation_keys)
        self.assertEqual(recent.track_id, 311)

    def test_spatial_duplicate_matches_violation_logged_in_same_frame(self) -> None:
        recent = pipeline_module._RecentViolation(
            violation_type=VIOLATION_HELMETLESS,
            last_frame=5,
            last_cx=100.0,
            last_cy=100.0,
            vx_per_frame=0.0,
            vy_per_frame=0.0,
            track_id=255,
            record_id=51,
            box_width=100.0,
            logged_frame=5,
        )
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.recent_violation_memory = [recent]
        pipeline.track_motion = {}
        pipeline.frame_number = 5

        duplicate = pipeline._find_recent_spatial_duplicate(
            VIOLATION_HELMETLESS, np.array([50.0, 50.0, 150.0, 150.0])
        )

        self.assertIs(duplicate, recent)

    def test_spatial_duplicate_ignores_a_different_violation_type(self) -> None:
        recent = pipeline_module._RecentViolation(
            violation_type=VIOLATION_WRONG_WAY,
            last_frame=5,
            last_cx=100.0,
            last_cy=100.0,
            vx_per_frame=0.0,
            vy_per_frame=0.0,
            track_id=255,
            record_id=51,
            box_width=100.0,
            logged_frame=5,
        )
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.recent_violation_memory = [recent]
        pipeline.track_motion = {}
        pipeline.frame_number = 5

        self.assertIsNone(
            pipeline._find_recent_spatial_duplicate(
                VIOLATION_HELMETLESS, np.array([50.0, 50.0, 150.0, 150.0])
            )
        )

    def test_all_motorcycle_violation_types_use_spatial_deduplication(self) -> None:
        violation_types = (
            VIOLATION_HELMETLESS,
            VIOLATION_PILLION_HELMETLESS,
            VIOLATION_TRIPLE_RIDING,
            VIOLATION_WRONG_WAY,
        )
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.can_log_violation = Mock(
            side_effect=[True, False] * len(violation_types)
        )
        pipeline.linked_track_violations = {}
        pipeline.track_motion = {}
        pipeline.frame_number = 5

        for index, violation_type in enumerate(violation_types):
            recent = pipeline_module._RecentViolation(
                violation_type=violation_type,
                last_frame=5,
                last_cx=100.0,
                last_cy=100.0,
                vx_per_frame=0.0,
                vy_per_frame=0.0,
                track_id=200 + index,
                record_id=51 + index,
                box_width=100.0,
                logged_frame=5,
            )
            pipeline.recent_violation_memory = [recent]

            can_record = pipeline._can_record_violation_event(
                300 + index,
                violation_type,
                "motorcycle",
                np.array([50.0, 50.0, 150.0, 150.0]),
            )

            self.assertFalse(can_record, violation_type)
            self.assertEqual(
                pipeline.linked_track_violations[(300 + index, violation_type)],
                51 + index,
            )
            self.assertFalse(
                pipeline._can_record_violation_event(
                    300 + index,
                    violation_type,
                    "motorcycle",
                    np.array([50.0, 50.0, 150.0, 150.0]),
                )
            )

    def test_spatial_duplicate_suppresses_write_after_tracker_id_switch(self) -> None:
        class FakeBoxes:
            def __init__(self, tracker_id: int, box: list[float]) -> None:
                self.xyxy = torch.tensor([box], dtype=torch.float32)
                self.conf = torch.tensor([0.9])
                self.cls = torch.tensor([3.0])
                self.id = torch.tensor([float(tracker_id)])

            def __len__(self) -> int:
                return len(self.xyxy)

        class FakeVehicleModel:
            def __init__(self) -> None:
                self.calls = 0

            def track(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                self.calls += 1
                if self.calls <= 8:
                    tracker_id, box = 255, [100.0, 0.0, 200.0, 100.0]
                else:
                    tracker_id, box = 311, [240.0, 0.0, 340.0, 100.0]
                return [
                    SimpleNamespace(boxes=FakeBoxes(tracker_id, box))
                ]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.vehicle_model = FakeVehicleModel()
        pipeline.enable_helmet_detection = True
        pipeline.enable_triple_riding_detection = False
        pipeline.enable_red_light_detection = False
        pipeline.signal_override = "Force GREEN"
        pipeline.expected_travel_direction = "Off"
        pipeline.stop_line_y = 0.72
        pipeline.confidence = 0.35
        pipeline.frame_number = 0
        pipeline.last_helmet_boxes = []
        pipeline.last_head_boxes = []
        pipeline.plate_frame_buffers = {}
        pipeline.plate_refresh_last_frame = {}
        pipeline.logged_track_violations = {}
        pipeline.last_tracker_seen_frame = {}
        pipeline.motorcycle_track_aliases = {}
        pipeline.motorcycle_track_states = {}
        pipeline.track_age = {}
        pipeline.track_motion = {}
        pipeline.recent_violation_memory = []
        pipeline.linked_track_violations = {}
        pipeline.previous_anchor_y = {}
        pipeline.previous_centers = {}
        pipeline.tracker_vehicle_type = {}
        pipeline.triple_riding_history = {}
        pipeline.wrong_way_center_history = {}
        pipeline.wrong_way_vote_history = {}
        pipeline.session_violation_keys = set()
        pipeline.database = Mock()
        pipeline.database.has_session_violation.return_value = False
        pipeline.database.has_recent_violation.return_value = False
        pipeline.video_session_id = "test-session"
        pipeline.last_frame_time = time.perf_counter()
        pipeline.fps = 0.0
        def fake_detect_no_helmet(
            frame: np.ndarray,
            boxes: list[np.ndarray],
            tracker_ids: list[int],
        ) -> list[np.ndarray]:
            helmet_boxes = [
                np.array(
                    [box[0] + 40, box[1] - 50, box[0] + 60, box[1] - 30]
                )
                for box in boxes
            ]
            pipeline.last_head_detections_by_motorcycle = {
                tracker_id: [(helmet_box, 1)]
                for tracker_id, helmet_box in zip(tracker_ids, helmet_boxes)
            }
            return helmet_boxes

        pipeline._detect_no_helmet = Mock(side_effect=fake_detect_no_helmet)
        pipeline._record_violation = Mock(
            return_value={
                "id": 51,
                "tracker_id": 255,
                "violation_type": VIOLATION_HELMETLESS,
            }
        )

        new_violations = []
        for _ in range(16):
            output = pipeline.process_frame(
                np.zeros((400, 400, 3), dtype=np.uint8)
            )
            new_violations.extend(output.new_violations)

        self.assertEqual(len(new_violations), 1)
        self.assertEqual(pipeline._record_violation.call_count, 1)
        self.assertEqual(
            pipeline.linked_track_violations[(311, VIOLATION_HELMETLESS)], 51
        )

    def test_motorcycle_id_stays_stable_after_short_tracker_id_switch(self) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.frame_number = 1
        pipeline.motorcycle_track_aliases = {}
        pipeline.motorcycle_track_states = {}

        first_id = pipeline._stabilize_motorcycle_tracker_ids(
            np.array([[100.0, 100.0, 200.0, 200.0]]),
            np.array([3]),
            np.array([12]),
        )
        pipeline.frame_number = 2
        reassigned_id = pipeline._stabilize_motorcycle_tracker_ids(
            np.array([[105.0, 102.0, 205.0, 202.0]]),
            np.array([3]),
            np.array([45]),
        )
        pipeline.frame_number = 3
        separate_vehicle_id = pipeline._stabilize_motorcycle_tracker_ids(
            np.array([[300.0, 100.0, 400.0, 200.0]]),
            np.array([3]),
            np.array([63]),
        )

        self.assertEqual(first_id.tolist(), [12])
        self.assertEqual(reassigned_id.tolist(), [12])
        self.assertEqual(separate_vehicle_id.tolist(), [63])

    def test_expanded_rider_zone_extends_upward_by_65_percent(self) -> None:
        self.assertEqual(
            _expanded_rider_zone(np.array([100.0, 100.0, 200.0, 200.0])),
            (88.0, 35.0, 212.0, 200.0),
        )

    def test_base_model_falls_back_to_pt_when_openvino_load_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "yolov8n.pt"
            partial_export = Path(directory) / "yolov8n_openvino_model"
            partial_export.mkdir()
            fallback_model = object()
            yolo = Mock(return_value=fallback_model)
            with (
                patch.object(
                    pipeline_module,
                    "_ensure_openvino_model",
                    return_value=partial_export,
                ),
                patch.object(
                    pipeline_module,
                    "_load_openvino_model",
                    side_effect=RuntimeError("TorchScript trace failed"),
                ),
            ):
                loaded_model = _load_vehicle_model(
                    yolo, weights_path, use_openvino=True
                )

        self.assertIs(loaded_model, fallback_model)
        yolo.assert_called_once_with(str(weights_path))
        self.assertFalse(partial_export.exists())

    def test_rider_count_ignores_people_far_from_motorcycle(self) -> None:
        motorcycle = np.array([100, 100, 200, 200])
        person_boxes = [
            np.array([140, 105, 160, 145]),
            np.array([165, 110, 185, 150]),
            np.array([145, 55, 165, 95]),
            np.array([240, 110, 270, 160]),
        ]

        self.assertEqual(_count_persons_on_motorcycle(person_boxes, motorcycle), 3)

    def test_rider_count_requires_35_percent_inside_padded_motorcycle_box(self) -> None:
        motorcycle = np.array([100.0, 100.0, 200.0, 200.0])
        person_boxes = [
            np.array([90.0, 75.0, 120.0, 125.0]),
            np.array([210.0, 75.0, 250.0, 195.0]),
            np.array([10.0, 70.0, 30.0, 120.0]),
        ]

        self.assertEqual(PERSON_MIN_MOTORCYCLE_IOA, 0.35)
        self.assertEqual(
            _count_persons_on_motorcycle(person_boxes, motorcycle), 1
        )

    def test_head_is_assigned_to_the_motorcycle_whose_zone_contains_it(self) -> None:
        left = np.array([100.0, 100.0, 200.0, 200.0])
        right = np.array([400.0, 100.0, 500.0, 200.0])

        self.assertEqual(
            pipeline_module._head_box_motorcycle_index(
                np.array([120.0, 60.0, 140.0, 80.0]), [left, right]
            ),
            0,
        )
        self.assertEqual(
            pipeline_module._head_box_motorcycle_index(
                np.array([420.0, 60.0, 440.0, 80.0]), [left, right]
            ),
            1,
        )
        self.assertIsNone(
            pipeline_module._head_box_motorcycle_index(
                np.array([250.0, 60.0, 270.0, 80.0]), [left, right]
            )
        )

    def test_head_search_zone_is_12_percent_wider_and_65_percent_taller(self) -> None:
        motorcycle = np.array([100.0, 100.0, 200.0, 200.0])

        self.assertEqual(
            _expanded_rider_zone(motorcycle),
            (88.0, 35.0, 212.0, 200.0),
        )

    def test_pillion_helmet_violation_requires_two_detected_riders(self) -> None:
        self.assertFalse(
            _helmet_violation_allowed(VIOLATION_PILLION_HELMETLESS, 1)
        )
        self.assertTrue(
            _helmet_violation_allowed(VIOLATION_PILLION_HELMETLESS, 2)
        )
        self.assertTrue(_helmet_violation_allowed(VIOLATION_HELMETLESS, 1))

    def test_helmet_roles_follow_expected_travel_direction(self) -> None:
        head_detections = [
            (np.array([80.0, 100.0, 100.0, 120.0]), 1),
            (np.array([140.0, 90.0, 160.0, 110.0]), 1),
        ]

        roles = _helmet_head_roles(
            head_detections, "Left to right", None, (120.0, 100.0)
        )

        self.assertEqual(roles[0][2], "Pillion Without Helmet")
        self.assertEqual(roles[1][2], "Rider Without Helmet")
        self.assertTrue(np.array_equal(roles[0][0], head_detections[0][0]))

    def test_nonhelmet_pillion_is_matched_to_person_not_helmeted_driver(self) -> None:
        driver_head = np.array([140.0, 90.0, 160.0, 110.0])
        pillion_head = np.array([80.0, 90.0, 100.0, 110.0])
        persons = [
            np.array([130.0, 80.0, 170.0, 180.0]),
            np.array([70.0, 80.0, 110.0, 180.0]),
        ]

        roles = _helmet_head_roles(
            [(driver_head, 0), (pillion_head, 1)],
            "Left to right",
            None,
            (120.0, 100.0),
            persons,
        )

        self.assertEqual(roles[0][2], VIOLATION_HELMETLESS)
        self.assertEqual(roles[1][2], VIOLATION_PILLION_HELMETLESS)
        self.assertEqual(roles[1][1], 1)

    def test_occluded_pillion_head_uses_helmeted_solo_person_as_front_rider(self) -> None:
        driver_head = np.array([140.0, 90.0, 160.0, 110.0])
        occluded_pillion_head = np.array([80.0, 90.0, 100.0, 110.0])
        visible_driver = np.array([130.0, 80.0, 170.0, 180.0])

        roles = _helmet_head_roles(
            [(driver_head, 0), (occluded_pillion_head, 1)],
            "Left to right",
            None,
            (120.0, 100.0),
            [visible_driver],
        )

        self.assertEqual(roles[0][2], VIOLATION_HELMETLESS)
        self.assertEqual(roles[1][2], VIOLATION_PILLION_HELMETLESS)

    def test_head_detection_is_assigned_to_only_one_overlapping_motorcycle(self) -> None:
        class FakeHelmetBoxes:
            cls = torch.tensor([1.0])
            conf = torch.tensor([0.9])

            def __init__(self, box: list[float]) -> None:
                self.xyxy = torch.tensor([box], dtype=torch.float32)

        class FakeHelmetModel:
            names = {0: "helmet", 1: "non-helmet"}

            def __init__(self) -> None:
                self.conf: float | None = None

            def predict(
                self, crops: list[np.ndarray], **kwargs: object
            ) -> list[object]:
                self.conf = float(kwargs["conf"])
                return [
                    SimpleNamespace(
                        boxes=FakeHelmetBoxes(box),
                        names=self.names,
                    )
                    for box in (
                        [150.0, 30.0, 190.0, 70.0],
                        [30.0, 30.0, 70.0, 70.0],
                    )
                ]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.enable_helmet_detection = True
        pipeline.helmet_model = FakeHelmetModel()
        pipeline.expected_travel_direction = "Left to right"
        pipeline.track_motion = {}
        motorcycle_boxes = [
            np.array([100.0, 100.0, 200.0, 200.0]),
            np.array([160.0, 100.0, 260.0, 200.0]),
        ]

        helmet_boxes = pipeline._detect_no_helmet(
            np.zeros((300, 400, 3), dtype=np.uint8),
            motorcycle_boxes,
            [40, 54],
        )

        self.assertEqual(pipeline.helmet_model.conf, HELMET_CONF_THRESHOLD)
        self.assertEqual(len(helmet_boxes), 1)
        self.assertEqual(len(pipeline.last_head_detections_by_motorcycle[40]), 1)
        self.assertEqual(pipeline.last_head_detections_by_motorcycle[54], [])

    def test_people_are_assigned_to_only_one_overlapping_motorcycle(self) -> None:
        motorcycle_boxes = [
            np.array([100.0, 100.0, 200.0, 200.0]),
            np.array([160.0, 100.0, 260.0, 200.0]),
        ]
        person = np.array([145.0, 90.0, 175.0, 190.0])

        assignments = pipeline_module._assign_person_boxes_to_motorcycles(
            [person], motorcycle_boxes, [40, 54]
        )

        self.assertEqual(assignments[40], [person])
        self.assertEqual(assignments[54], [])

    def test_person_assignment_uses_feet_to_motorcycle_bottom_center(self) -> None:
        motorcycle_boxes = [
            np.array([130.0, 0.0, 230.0, 100.0]),
            np.array([170.0, 90.0, 270.0, 190.0]),
        ]
        person = np.array([170.0, 40.0, 210.0, 200.0])

        assignments = pipeline_module._assign_person_boxes_to_motorcycles(
            [person], motorcycle_boxes, [10, 54]
        )

        self.assertEqual(assignments[10], [])
        self.assertEqual(assignments[54], [person])

    def test_triple_riding_includes_person_detections_and_labels_riders(self) -> None:
        class FakeBoxes:
            xyxy = torch.tensor(
                [
                    [100.0, 100.0, 200.0, 200.0],
                    [110.0, 80.0, 145.0, 170.0],
                    [111.0, 81.0, 146.0, 171.0],
                    [170.0, 75.0, 185.0, 185.0],
                ]
            )
            conf = torch.full((4,), 0.9)
            cls = torch.tensor([3.0, 0.0, 0.0, 0.0])
            id = torch.tensor([1.0, -1.0, -1.0, -1.0])

            def __len__(self) -> int:
                return len(self.xyxy)

        class FakeModel:
            def __init__(self) -> None:
                self.kwargs: dict[str, object] = {}
                self.calls = 0

            def track(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                self.kwargs = kwargs
                self.calls += 1
                return [SimpleNamespace(boxes=FakeBoxes())]

        class FakeHelmetBoxes:
            xyxy = torch.tensor(
                [
                    [30.0, 15.0, 45.0, 35.0],
                    [65.0, 20.0, 80.0, 40.0],
                    [95.0, 18.0, 110.0, 38.0],
                ]
            )
            conf = torch.full((3,), 0.9)
            cls = torch.tensor([0.0, 0.0, 0.0])

        class FakeHelmetModel:
            names = {0: "with_helmet", 1: "without_helmet"}

            def predict(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                return [
                    SimpleNamespace(boxes=FakeHelmetBoxes(), names=self.names)
                ]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.vehicle_model = FakeModel()
        pipeline.enable_helmet_detection = True
        pipeline.helmet_model = FakeHelmetModel()
        pipeline.enable_triple_riding_detection = True
        pipeline.enable_red_light_detection = False
        pipeline.signal_override = "Force GREEN"
        pipeline.expected_travel_direction = "Off"
        pipeline.stop_line_y = 0.72
        pipeline.confidence = 0.35
        pipeline.frame_number = 0
        pipeline.last_helmet_boxes = []
        pipeline.last_head_boxes = []
        pipeline.plate_frame_buffers = {}
        pipeline.plate_refresh_last_frame = {}
        pipeline.logged_track_violations = {}
        pipeline.last_tracker_seen_frame = {}
        pipeline.motorcycle_track_aliases = {}
        pipeline.motorcycle_track_states = {}
        pipeline.track_age = {}
        pipeline.track_motion = {}
        pipeline.recent_violation_memory = []
        pipeline.linked_track_violations = {}
        pipeline.previous_anchor_y = {}
        pipeline.previous_centers = {}
        pipeline.tracker_vehicle_type = {1: "motorcycle"}
        pipeline.triple_riding_history = {}
        pipeline.wrong_way_center_history = {}
        pipeline.wrong_way_vote_history = {}
        pipeline.session_violation_keys = set()
        pipeline.database = Mock()
        pipeline.database.has_session_violation.return_value = False
        pipeline.database.has_recent_violation.return_value = False
        pipeline.video_session_id = "test-session"
        pipeline.last_frame_time = time.perf_counter()
        pipeline.fps = 0.0
        expected_record = {"id": 1, "violation_type": VIOLATION_TRIPLE_RIDING}
        pipeline._record_violation = Mock(return_value=expected_record)

        violations = []
        with patch.object(
            pipeline_module.cv2, "putText", wraps=pipeline_module.cv2.putText
        ) as put_text:
            first_violation_frame = None
            for frame_index in range(12):
                result = pipeline.process_frame(
                    np.zeros((400, 400, 3), dtype=np.uint8)
                )
                if result.new_violations and first_violation_frame is None:
                    first_violation_frame = frame_index
                violations.extend(result.new_violations)

        # Never on the first frames: the track must be old enough and the
        # candidate must persist for the required streak.
        self.assertIsNotNone(first_violation_frame)
        self.assertGreaterEqual(first_violation_frame + 1, MIN_TRACK_AGE)
        self.assertEqual(violations, [expected_record])
        self.assertEqual(pipeline._record_violation.call_count, 1)
        self.assertEqual(
            pipeline._record_violation.call_args.args[3],
            VIOLATION_TRIPLE_RIDING,
        )
        self.assertEqual(pipeline.vehicle_model.calls, 12)
        self.assertEqual(pipeline.vehicle_model.kwargs["imgsz"], MODEL_IMGSZ)
        self.assertEqual(pipeline.vehicle_model.kwargs["conf"], 0.25)
        self.assertTrue(pipeline.vehicle_model.kwargs["persist"])
        self.assertEqual(
            pipeline.vehicle_model.kwargs["tracker"], str(TRACKER_CONFIG_PATH)
        )
        self.assertEqual(
            pipeline.vehicle_model.kwargs["classes"], [0, 2, 3, 5, 7, 9]
        )
        self.assertTrue(
            any(
                call.args[1].startswith("motorcycle #")
                and "| Riders: 3" in call.args[1]
                for call in put_text.call_args_list
            )
        )

    def test_person_boxes_use_nms_to_remove_duplicate_detections(self) -> None:
        class FakeBoxes:
            xyxy = torch.tensor(
                [
                    [10.0, 10.0, 40.0, 80.0],
                    [11.0, 11.0, 41.0, 81.0],
                    [70.0, 10.0, 100.0, 80.0],
                ]
            )
            conf = torch.tensor([0.8, 0.95, 0.7])
            cls = torch.tensor([0.0, 0.0, 0.0])

            def __len__(self) -> int:
                return len(self.xyxy)

        result = SimpleNamespace(boxes=FakeBoxes())

        nms = pipeline_module.cv2.dnn.NMSBoxes
        with patch.object(
            pipeline_module.cv2.dnn, "NMSBoxes", wraps=nms
        ) as nms_boxes:
            people = TrafficViolationPipeline._person_boxes(result)

        self.assertEqual(PERSON_CONF_THRESHOLD, 0.25)
        self.assertEqual(PERSON_NMS_IOU_THRESHOLD, 0.55)
        self.assertEqual(nms_boxes.call_args.kwargs["nms_threshold"], 0.55)
        self.assertEqual(len(people), 2)
        self.assertTrue(
            any(np.array_equal(person, [11, 11, 41, 81]) for person in people)
        )

    def test_head_search_zone_is_clipped_to_the_frame_border(self) -> None:
        helmet_model = Mock()
        helmet_model.names = {0: "helmet", 1: "non-helmet"}
        helmet_model.predict.return_value = [
            SimpleNamespace(boxes=None, names=helmet_model.names)
        ]
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.enable_helmet_detection = True
        pipeline.helmet_model = helmet_model

        # The rider zone would start 55 px above the frame; it is clipped to 0.
        result = pipeline._detect_no_helmet(
            np.zeros((300, 400, 3), dtype=np.uint8),
            [np.array([100.0, 10.0, 200.0, 110.0])],
            [40],
        )

        self.assertEqual(result, [])
        helmet_model.predict.assert_called_once()
        crop = helmet_model.predict.call_args.args[0]
        self.assertEqual(crop.shape, (120, 248, 3))
        self.assertEqual(pipeline.last_head_detections_by_motorcycle, {40: []})

    def test_violation_streak_requires_consecutive_frames(self) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.violation_candidate_streaks = {}
        event = (40, VIOLATION_PILLION_HELMETLESS, "motorcycle", np.zeros(4))

        for frame_number in range(1, VIOLATION_STREAK_REQUIRED_FRAMES):
            pipeline.frame_number = frame_number
            self.assertEqual(
                pipeline._update_violation_candidate_streaks([event]), set()
            )

        pipeline.frame_number = VIOLATION_STREAK_REQUIRED_FRAMES
        self.assertEqual(
            pipeline._update_violation_candidate_streaks([event]),
            {(40, VIOLATION_PILLION_HELMETLESS)},
        )

        # A gap of three frames resets the streak.
        pipeline.frame_number += 3
        self.assertEqual(
            pipeline._update_violation_candidate_streaks([event]),
            set(),
        )

    def test_violation_streak_tolerates_one_missed_frame(self) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.violation_candidate_streaks = {}
        event = (40, VIOLATION_HELMETLESS, "motorcycle", np.zeros(4))

        pipeline.frame_number = 1
        pipeline._update_violation_candidate_streaks([event])
        pipeline.frame_number = 2  # event missing in this frame
        pipeline._update_violation_candidate_streaks([])
        pipeline.frame_number = 3
        self.assertEqual(
            pipeline._update_violation_candidate_streaks([event]),
            {(40, VIOLATION_HELMETLESS)},
        )

    def test_helmet_detection_runs_every_frame_and_triggers_on_class_one(self) -> None:
        class FakeBoxes:
            def __init__(
                self,
                xyxy: list[list[float]],
                class_ids: list[float],
                motorcycle_tracker_id: int = 1,
            ) -> None:
                self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
                self.conf = torch.full((len(class_ids),), 0.9)
                self.cls = torch.tensor(class_ids, dtype=torch.float32)
                self.id = torch.tensor(
                    [float(motorcycle_tracker_id)]
                    + [-1.0] * (len(class_ids) - 1)
                )

            def __len__(self) -> int:
                return len(self.xyxy)

        class FakeVehicleModel:
            def __init__(self) -> None:
                self.calls = 0

            def track(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                self.calls += 1
                boxes = FakeBoxes(
                    [
                        [100.0, 100.0, 200.0, 200.0],
                        [110.0, 80.0, 125.0, 170.0],
                        [140.0, 90.0, 155.0, 180.0],
                        [170.0, 75.0, 185.0, 185.0],
                    ],
                    [3.0, 0.0, 0.0, 0.0],
                    motorcycle_tracker_id=101,
                )
                return [SimpleNamespace(boxes=boxes)]

        class FakeHelmetModel:
            names = {0: "With helmet", 1: "Without helmet"}

            def __init__(self) -> None:
                self.calls = 0
                self.imgsz: int | None = None
                self.conf: float | None = None
                self.input_shapes: list[tuple[int, ...]] = []

            def predict(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                self.calls += 1
                self.imgsz = int(kwargs["imgsz"])
                self.conf = float(kwargs["conf"])
                self.input_shapes.append(frame.shape)
                detected_heads = [
                    [30.0, 15.0, 45.0, 35.0],
                    [65.0, 20.0, 80.0, 40.0],
                ]
                class_ids = [1] * len(detected_heads)
                boxes = FakeBoxes(detected_heads, class_ids)
                return [SimpleNamespace(boxes=boxes, names=self.names)]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.vehicle_model = FakeVehicleModel()
        pipeline.helmet_model = FakeHelmetModel()
        pipeline.enable_helmet_detection = True
        pipeline.enable_triple_riding_detection = False
        pipeline.enable_red_light_detection = False
        pipeline.signal_override = "Force GREEN"
        pipeline.expected_travel_direction = "Left to right"
        pipeline.stop_line_y = 0.72
        pipeline.confidence = 0.35
        pipeline.frame_number = 0
        pipeline.last_helmet_boxes = []
        pipeline.plate_frame_buffers = {}
        pipeline.plate_refresh_last_frame = {}
        pipeline.logged_track_violations = {}
        pipeline.last_tracker_seen_frame = {}
        pipeline.motorcycle_track_aliases = {}
        pipeline.motorcycle_track_states = {}
        pipeline.track_age = {}
        pipeline.track_motion = {}
        pipeline.recent_violation_memory = []
        pipeline.linked_track_violations = {}
        pipeline.previous_anchor_y = {}
        pipeline.previous_centers = {}
        pipeline.tracker_vehicle_type = {1: "motorcycle"}
        pipeline.triple_riding_history = {}
        pipeline.wrong_way_center_history = {}
        pipeline.wrong_way_vote_history = {}
        pipeline.session_violation_keys = set()
        pipeline.database = Mock()
        pipeline.database.has_session_violation.return_value = False
        pipeline.database.has_recent_violation.return_value = False
        pipeline.video_session_id = "test-session"
        pipeline.last_frame_time = time.perf_counter()
        pipeline.fps = 0.0
        pipeline._record_violation = Mock(
            side_effect=lambda *args: {"id": 1, "violation_type": args[3]}
        )

        new_violations = []
        for frame_index in range(12):
            result = pipeline.process_frame(
                np.zeros((400, 400, 3), dtype=np.uint8)
            )
            if frame_index + 1 < MIN_TRACK_AGE:
                self.assertEqual(result.new_violations, [])
            new_violations.extend(result.new_violations)

        self.assertEqual(pipeline.helmet_model.calls, 12)
        self.assertEqual(pipeline.helmet_model.imgsz, MODEL_IMGSZ)
        self.assertEqual(pipeline.helmet_model.conf, HELMET_CONF_THRESHOLD)
        self.assertEqual(pipeline.helmet_model.input_shapes[0], (230, 248, 3))
        self.assertEqual(
            {item["violation_type"] for item in new_violations},
            {VIOLATION_HELMETLESS, VIOLATION_PILLION_HELMETLESS},
        )
        self.assertEqual(len(new_violations), 2)
        self.assertEqual(pipeline._record_violation.call_count, 2)
        self.assertEqual(
            {call.args[2] for call in pipeline._record_violation.call_args_list},
            {101},
        )

    def test_helmet_detection_uses_configured_confidence_threshold(self) -> None:
        class FakeHelmetBoxes:
            xyxy = torch.tensor([[10.0, 10.0, 40.0, 40.0]])
            cls = torch.tensor([1.0])

            def __init__(self, confidence: float) -> None:
                self.conf = torch.tensor([confidence])

        class FakeHelmetModel:
            names = {0: "helmet", 1: "non-helmet"}

            def __init__(self) -> None:
                self.confidence = HELMET_CONF_THRESHOLD - 0.01
                self.input_shape: tuple[int, ...] | None = None

            def predict(self, frame: np.ndarray, **kwargs: object) -> list[object]:
                self.input_shape = frame.shape
                return [
                    SimpleNamespace(
                        boxes=FakeHelmetBoxes(self.confidence),
                        names=self.names,
                    )
                ]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.enable_helmet_detection = True
        pipeline.helmet_model = FakeHelmetModel()
        pipeline.confidence = 0.25
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        motorcycle_box = np.array([100.0, 100.0, 200.0, 200.0])

        low_confidence_boxes = pipeline._detect_no_helmet(
            frame, [motorcycle_box]
        )
        pipeline.helmet_model.confidence = HELMET_CONF_THRESHOLD + 0.01
        accepted_boxes = pipeline._detect_no_helmet(frame, [motorcycle_box])

        self.assertEqual(pipeline.helmet_model.input_shape, (230, 248, 3))
        self.assertEqual(low_confidence_boxes, [])
        self.assertEqual(len(accepted_boxes), 1)

    def test_helmet_crops_include_rider_area_and_batch_motorcycles(self) -> None:
        class FakeHelmetBoxes:
            cls = torch.tensor([1.0])
            conf = torch.tensor([0.9])
            xyxy = torch.tensor([[90.0, 60.0, 130.0, 100.0]])

        class FakeHelmetModel:
            names = {0: "helmet", 1: "non-helmet"}

            def __init__(self) -> None:
                self.crops: list[np.ndarray] = []
                self.kwargs: dict[str, object] = {}

            def predict(
                self, crops: list[np.ndarray], **kwargs: object
            ) -> list[object]:
                self.crops = crops
                self.kwargs = kwargs
                return [
                    SimpleNamespace(boxes=FakeHelmetBoxes(), names=self.names)
                    for _ in crops
                ]

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.enable_helmet_detection = True
        pipeline.helmet_model = FakeHelmetModel()
        pipeline.confidence = 0.25
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        frame[:100] = 50
        motorcycle_boxes = [
            np.array([100.0, 100.0, 200.0, 200.0]),
            np.array([220.0, 120.0, 320.0, 220.0]),
        ]

        helmet_boxes = pipeline._detect_no_helmet(frame, motorcycle_boxes)

        self.assertEqual(len(pipeline.helmet_model.crops), 2)
        self.assertEqual(
            [crop.shape for crop in pipeline.helmet_model.crops],
            [(230, 248, 3), (230, 248, 3)],
        )
        # The crop reaches above the bike into the grey area (contrast
        # enhancement may shift 50 slightly) and ends on the black road.
        first_crop = pipeline.helmet_model.crops[0]
        self.assertAlmostEqual(int(first_crop[0, 0, 0]), 50, delta=10)
        self.assertLess(int(first_crop[-1, 0, 0]), 10)
        self.assertEqual(pipeline.helmet_model.kwargs["batch"], 2)
        self.assertEqual(len(helmet_boxes), 2)
        self.assertTrue(
            np.array_equal(helmet_boxes[0], [133.0, 65.0, 153.0, 85.0])
        )
        self.assertTrue(
            np.array_equal(helmet_boxes[1], [253.0, 85.0, 273.0, 105.0])
        )

    def test_hd_inference_boxes_map_back_to_original_frame_coordinates(self) -> None:
        orig_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        inference_frame, scale_x, scale_y = _resize_for_inference(orig_frame)
        class FakeBoxes:
            xyxy = torch.tensor([[10.0, 20.0, 100.0, 120.0]])
            conf = torch.tensor([0.9])
            cls = torch.tensor([3.0])
            id = torch.tensor([17.0])

            def __len__(self) -> int:
                return len(self.xyxy)

        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.confidence = 0.25
        mapped_boxes, _, _ = pipeline._tracked_vehicle_arrays(
            SimpleNamespace(boxes=FakeBoxes()),
            y_offset=int(inference_frame.shape[0] * 0.25),
            scale_x=scale_x,
            scale_y=scale_y,
        )

        self.assertEqual(inference_frame.shape, (234, 416, 3))
        self.assertTrue(
            np.allclose(
                mapped_boxes[0],
                [
                    10.0 * scale_x,
                    (20.0 + 58) * scale_y,
                    100.0 * scale_x,
                    (120.0 + 58) * scale_y,
                ],
            )
        )

    def test_wrong_way_motion_respects_expected_direction(self) -> None:
        previous = (100.0, 100.0)

        self.assertTrue(
            _is_wrong_way_motion(previous, (95.0, 100.0), "Left to right")
        )
        self.assertFalse(
            _is_wrong_way_motion(previous, (105.0, 100.0), "Left to right")
        )

    def test_wrong_way_motion_is_disabled_by_default(self) -> None:
        self.assertFalse(
            _is_wrong_way_motion((100.0, 100.0), (50.0, 100.0), "Off")
        )

    def test_wrong_way_window_accumulates_slow_displacement(self) -> None:
        centers = deque((float(index * 3), 100.0) for index in range(8))

        self.assertTrue(_is_wrong_way_window(centers, "Right to left"))
        self.assertFalse(_is_wrong_way_window(centers, "Left to right"))
        self.assertFalse(
            _is_wrong_way_window(deque(list(centers)[:7]), "Right to left")
        )

    def test_plate_frame_buffer_keeps_a_bounded_sharpest_set(self) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.plate_frame_buffers = {}
        box = np.array([2, 2, 18, 18])
        sharp_frame = np.zeros((20, 20, 3), dtype=np.uint8)
        sharp_frame[2:18, 2:18] = (
            np.indices((16, 16)).sum(axis=0)[:, :, None] % 2 * 255
        )
        pipeline._buffer_plate_frame(sharp_frame, 62, box)
        for value in range(MAX_OCR_FRAMES_PER_TRACKER + 1):
            pipeline._buffer_plate_frame(
                np.full((20, 20, 3), value, dtype=np.uint8), 62, box
            )

        buffered = pipeline.plate_frame_buffers[62]

        self.assertEqual(len(buffered), MAX_OCR_FRAMES_PER_TRACKER)
        self.assertGreater(buffered[0][0], buffered[-1][0])
        self.assertEqual(buffered[0][1].shape, (18, 18, 3))
        self.assertIsNone(buffered[0][2])
        self.assertAlmostEqual(buffered[0][3], 16 / 18)

    def test_plate_frame_buffer_pads_vehicle_bbox_upward(self) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.plate_frame_buffers = {}
        frame = np.zeros((120, 100, 3), dtype=np.uint8)

        pipeline._buffer_plate_frame(
            frame, 9, np.array([20, 30, 60, 80]), vertical_motion=3.0
        )

        _, crop, vertical_motion, aspect_ratio = pipeline.plate_frame_buffers[9][0]
        self.assertEqual(crop.shape, (58, 44, 3))
        self.assertEqual(vertical_motion, 3.0)
        self.assertAlmostEqual(aspect_ratio, 40 / 58)

    def test_plate_frame_buffer_for_motorcycles_keeps_only_the_lower_chassis(
        self,
    ) -> None:
        pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
        pipeline.plate_frame_buffers = {}
        frame = np.zeros((120, 100, 3), dtype=np.uint8)

        pipeline._buffer_plate_frame(
            frame, 9, np.array([20, 30, 60, 80]), is_motorcycle=True
        )

        crop = pipeline.plate_frame_buffers[9][0][1]
        # Starts 38% down the box (riders are excluded) and ends 3% below it.
        self.assertEqual(crop.shape, (33, 44, 3))

    def test_later_plate_read_updates_the_existing_violation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            crop = np.ones((24, 48, 3), dtype=np.uint8)
            pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
            pipeline.logged_track_violations = {(6, VIOLATION_HELMETLESS): 31}
            pipeline.plate_refresh_last_frame = {}
            pipeline.frame_number = 30
            pipeline.evidence_dir = Path(directory)
            pipeline.video_session_id = "session-a"
            pipeline.plate_frame_buffers = {6: [(10.0, crop, 1.0, 1.2)]}
            pipeline.tracker_vehicle_type = {6: "motorcycle"}
            pipeline.plate_reader = SimpleNamespace(
                read_candidates=Mock(
                    return_value=SimpleNamespace(
                        text="UP15DJ1493",
                        confidence=0.91,
                        crop=crop,
                    )
                )
            )
            pipeline.database = Mock()
            pipeline.database.update_violation_plate.return_value = True

            pipeline._refresh_plate_record(6)

            update_call = pipeline.database.update_violation_plate.call_args.kwargs
            self.assertEqual(update_call["violation_id"], 31)
            self.assertEqual(update_call["plate_number"], "UP15DJ1493")
            self.assertTrue(Path(update_call["plate_image_path"]).is_file())

    def test_violation_evidence_uses_original_frame_and_jpeg_quality_98(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            orig_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            vehicle_crop = orig_frame[200:700, 300:900].copy()
            plate_crop = np.ones((40, 120, 3), dtype=np.uint8)
            pipeline = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
            pipeline.evidence_dir = Path(directory)
            pipeline.video_session_id = "session-a"
            pipeline.plate_reader = SimpleNamespace(
                read_candidates=Mock(
                    return_value=SimpleNamespace(
                        text="UP15DJ1493",
                        confidence=0.9,
                        valid=True,
                        crop=plate_crop,
                    )
                )
            )
            pipeline.database = Mock()
            pipeline.database.has_session_violation.return_value = False
            pipeline.database.has_recent_violation.return_value = False
            pipeline.database.add_violation.return_value = 44
            pipeline.session_violation_keys = set()

            with patch.object(
                pipeline_module.cv2, "imwrite", return_value=True
            ) as imwrite:
                record = pipeline._record_violation(
                    orig_frame,
                    orig_frame.copy(),
                    9,
                    VIOLATION_HELMETLESS,
                    "motorcycle",
                    np.array([300, 200, 900, 700]),
                    [(15.0, vehicle_crop, None, 1.2)],
                )

        self.assertEqual(record["id"], 44)
        self.assertEqual(
            pipeline.plate_reader.read_candidates.call_args.args[0][0].shape,
            (500, 600, 3),
        )
        self.assertEqual(imwrite.call_args_list[0].args[1].shape, orig_frame.shape)
        self.assertEqual(imwrite.call_args_list[1].args[1].shape, plate_crop.shape)
        for call in imwrite.call_args_list:
            self.assertEqual(
                call.args[2],
                [pipeline_module.cv2.IMWRITE_JPEG_QUALITY, 98],
            )


if __name__ == "__main__":
    unittest.main()
