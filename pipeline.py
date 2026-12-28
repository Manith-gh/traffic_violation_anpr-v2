"""Video and image inference, tracking, rule evaluation, ANPR, and evidence capture."""

from __future__ import annotations

import logging
import re
import shutil
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import cv2
import numpy as np
import yaml

if __package__:
    from .anpr import PlateReader
    from .config import (
        COOLDOWN_SECONDS,
        DEFAULT_CONFIDENCE,
        DEFAULT_MODEL,
        DEFAULT_STOP_LINE_Y,
        EVIDENCE_DIR,
        HELMET_CLASS_ID,
        HELMET_CONF_THRESHOLD,
        HELMET_MODEL_PATH,
        MODEL_IMGSZ,
        NO_HELMET_CLASS_ID,
        PLATE_MODEL_PATH,
        ROI_TOP_CROP,
        TRAFFIC_LIGHT_CLASS_ID,
        TRACKER_CONFIG_PATH,
        TRACKER_LOST_BUFFER,
        USE_OPENVINO_FOR_CUSTOM_MODELS,
        VEHICLE_CLASS_IDS,
        WRONG_WAY_CENTER_WINDOW,
        WRONG_WAY_MIN_DISPLACEMENT,
        WRONG_WAY_REQUIRED_VOTES,
        WRONG_WAY_VOTE_WINDOW,
        VIOLATION_HELMETLESS,
        VIOLATION_PILLION_HELMETLESS,
        VIOLATION_RED_LIGHT,
        VIOLATION_TRIPLE_RIDING,
        VIOLATION_WRONG_WAY,
    )
    from .database import ViolationDatabase
else:
    from anpr import PlateReader
    from config import (
        COOLDOWN_SECONDS,
        DEFAULT_CONFIDENCE,
        DEFAULT_MODEL,
        DEFAULT_STOP_LINE_Y,
        EVIDENCE_DIR,
        HELMET_CLASS_ID,
        HELMET_CONF_THRESHOLD,
        HELMET_MODEL_PATH,
        MODEL_IMGSZ,
        NO_HELMET_CLASS_ID,
        PLATE_MODEL_PATH,
        ROI_TOP_CROP,
        TRAFFIC_LIGHT_CLASS_ID,
        TRACKER_CONFIG_PATH,
        TRACKER_LOST_BUFFER,
        USE_OPENVINO_FOR_CUSTOM_MODELS,
        VEHICLE_CLASS_IDS,
        WRONG_WAY_CENTER_WINDOW,
        WRONG_WAY_MIN_DISPLACEMENT,
        WRONG_WAY_REQUIRED_VOTES,
        WRONG_WAY_VOTE_WINDOW,
        VIOLATION_HELMETLESS,
        VIOLATION_PILLION_HELMETLESS,
        VIOLATION_RED_LIGHT,
        VIOLATION_TRIPLE_RIDING,
        VIOLATION_WRONG_WAY,
    )
    from database import ViolationDatabase

LOGGER = logging.getLogger(__name__)
MAX_OCR_FRAMES_PER_TRACKER = 12
MAX_MOTORCYCLE_ID_REASSOCIATION_GAP = 45
MIN_TRACK_AGE = 4
SPATIAL_DEDUP_MAX_FRAMES = 240
SPATIAL_DEDUP_MIN_DISTANCE = 380.0
HELMET_CROP_ZOOM = 2.0
EFFECTIVE_HELMET_CONF = HELMET_CONF_THRESHOLD
PERSON_CONF_THRESHOLD = 0.25
PERSON_MIN_MOTORCYCLE_IOA = 0.35
PERSON_NMS_IOU_THRESHOLD = 0.55
VIOLATION_STREAK_REQUIRED_FRAMES = 2
AUTO_FLOW_MIN_SAMPLES = 15
AUTO_FLOW_MIN_RATIO = 0.65
INDIAN_PLATE_PREFIX_RE = re.compile(
    r"^(AN|AP|AR|AS|BR|CG|CH|DD|DL|DN|GA|GJ|HP|HR|JH|JK|KA|KL|LA|LD|MH|ML|MN|MP|MZ|NL|OD|OR|PB|PY|RJ|SK|TN|TR|TS|UK|UP|WB)[0-9]{2}"
)
SignalOverride = Literal["Auto", "Force RED", "Force GREEN"]
TravelDirection = Literal[
    "Auto (Majority flow)",
    "Off",
    "Left to right",
    "Right to left",
    "Top to bottom",
    "Bottom to top",
]


def _clean_indian_plate(text: str) -> str:
    """Return normalized plate text only if it begins with a valid Indian RTO prefix."""
    cleaned = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    if not INDIAN_PLATE_PREFIX_RE.match(cleaned) or not re.fullmatch(
        r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}", cleaned
    ):
        return ""
    return cleaned


@dataclass
class ProcessingResult:
    """Frame output and cumulative processing counters."""

    frame: np.ndarray
    fps: float
    total_violations: int
    signal_state: str
    new_violations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _MotorcycleTrackState:
    last_seen_frame: int
    last_box: np.ndarray
    previous_seen_frame: int | None = None
    previous_box: np.ndarray | None = None


@dataclass
class _TrackMotionState:
    last_seen_frame: int
    cx: float
    cy: float
    vx_per_frame: float
    vy_per_frame: float
    box_width: float


@dataclass
class _RecentViolation:
    violation_type: str
    last_frame: int
    last_cx: float
    last_cy: float
    vx_per_frame: float
    vy_per_frame: float
    track_id: int
    record_id: int
    box_width: float
    logged_frame: int


def _resize_for_inference(
    orig_frame: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Downsize large frames to the model input scale and return reverse scales."""
    height, width = orig_frame.shape[:2]
    scale = min(1.0, MODEL_IMGSZ / max(height, width))
    if scale == 1.0:
        return orig_frame, 1.0, 1.0
    inference_width = max(1, int(round(width * scale)))
    inference_height = max(1, int(round(height * scale)))
    inference_frame = cv2.resize(
        orig_frame,
        (inference_width, inference_height),
        interpolation=cv2.INTER_AREA,
    )
    return (
        inference_frame,
        width / inference_width,
        height / inference_height,
    )


def _normalized_class_name(name: Any) -> str:
    """Normalize model class names for reliable helmet-class matching."""
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _no_helmet_class_ids(names: Any) -> set[int]:
    """Return the configured no-helmet ID when its class name matches."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {
        int(class_id)
        for class_id, name in items
        if int(class_id) == NO_HELMET_CLASS_ID
        and (
            "no_helmet" in _normalized_class_name(name)
            or "without_helmet" in _normalized_class_name(name)
            or "non_helmet" in _normalized_class_name(name)
            or "helmetless" in _normalized_class_name(name)
        )
    }


def _helmet_head_class_ids(names: Any) -> set[int]:
    """Find helmet/no-helmet classes that represent individual rider heads."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {
        int(class_id)
        for class_id, name in items
        if int(class_id) in {HELMET_CLASS_ID, NO_HELMET_CLASS_ID}
        and "helmet" in _normalized_class_name(name)
    }


def _expanded_rider_zone(
    motorcycle_box: np.ndarray,
) -> tuple[float, float, float, float]:
    """Include the rider & pillion head area above the motorcycle without grabbing neighbors."""
    x1, y1, x2, y2 = (float(value) for value in motorcycle_box)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return (
        x1 - 0.12 * width,
        y1 - 0.65 * height,
        x2 + 0.12 * width,
        y2,
    )


def _boxes_overlap(
    first: np.ndarray, second: tuple[float, float, float, float]
) -> bool:
    """Return whether two xyxy boxes overlap by a positive area."""
    return (
        min(float(first[2]), second[2]) > max(float(first[0]), second[0])
        and min(float(first[3]), second[3]) > max(float(first[1]), second[1])
    )


def _head_box_motorcycle_index(
    head_box: np.ndarray,
    motorcycle_boxes: list[np.ndarray],
) -> int | None:
    """Choose one motorcycle whose rider zone best contains a detected head."""
    head_area = max(
        1.0,
        float(head_box[2] - head_box[0]) * float(head_box[3] - head_box[1]),
    )
    head_center_x = (float(head_box[0]) + float(head_box[2])) / 2.0
    candidates: list[tuple[float, float, int]] = []
    for index, motorcycle_box in enumerate(motorcycle_boxes):
        zone = _expanded_rider_zone(motorcycle_box)
        if not _boxes_overlap(head_box, zone):
            continue
        intersection = max(
            0.0,
            min(float(head_box[2]), zone[2]) - max(float(head_box[0]), zone[0]),
        ) * max(
            0.0,
            min(float(head_box[3]), zone[3]) - max(float(head_box[1]), zone[1]),
        )
        zone_area = max(0.0, zone[2] - zone[0]) * max(
            0.0, zone[3] - zone[1]
        )
        union = head_area + zone_area - intersection
        iou = intersection / union if union > 0 else 0.0
        motorcycle_center_x = (
            float(motorcycle_box[0]) + float(motorcycle_box[2])
        ) / 2.0
        candidates.append(
            (
                -iou,
                abs(head_center_x - motorcycle_center_x),
                index,
            )
        )
    return min(candidates)[2] if candidates else None


def _assign_person_boxes_to_motorcycles(
    person_boxes: list[np.ndarray],
    motorcycle_boxes: list[np.ndarray],
    tracker_ids: list[int],
) -> dict[int, list[np.ndarray]]:
    """Associate each person with at most one motorcycle for rider counting."""
    assigned: dict[int, list[np.ndarray]] = {
        tracker_id: [] for tracker_id in tracker_ids
    }
    for person_box in person_boxes:
        candidates: list[tuple[float, int]] = []
        person_center_x = (float(person_box[0]) + float(person_box[2])) / 2.0
        person_foot_y = float(person_box[3])
        for index, motorcycle_box in enumerate(motorcycle_boxes):
            bike_x1, _, bike_x2, bike_y2 = (float(v) for v in motorcycle_box)
            bike_w = max(1.0, bike_x2 - bike_x1)
            if not (bike_x1 - 0.12 * bike_w <= person_center_x <= bike_x2 + 0.12 * bike_w):
                continue
            if _count_persons_on_motorcycle([person_box], motorcycle_box) == 0:
                continue
            motorcycle_center_x = (bike_x1 + bike_x2) / 2.0
            distance = float(
                np.hypot(
                    person_center_x - motorcycle_center_x,
                    person_foot_y - bike_y2,
                )
            )
            candidates.append((distance, index))
        if candidates:
            assigned[tracker_ids[min(candidates)[1]]].append(person_box)
    return assigned


def _ensure_openvino_model(YOLO: Any, weights_path: Path) -> Path:
    """Export a PyTorch model once and return its OpenVINO model directory."""
    exported_path = weights_path.with_name(f"{weights_path.stem}_openvino_model")
    if exported_path.is_dir():
        metadata_path = exported_path / "metadata.yaml"
        metadata: Any = {}
        if metadata_path.is_file():
            with metadata_path.open(encoding="utf-8") as metadata_file:
                metadata = yaml.safe_load(metadata_file) or {}
        exported_imgsz = metadata.get("imgsz")
        if exported_imgsz == [MODEL_IMGSZ, MODEL_IMGSZ]:
            return exported_path
        shutil.rmtree(exported_path)

    LOGGER.info("Exporting %s to OpenVINO format", weights_path)
    model = YOLO(str(weights_path))
    exported = model.export(format="openvino", imgsz=MODEL_IMGSZ, batch=1)
    if exported is not None:
        exported_path = Path(exported)
    if not exported_path.is_dir():
        raise OSError(f"OpenVINO export did not create a model directory: {exported_path}")
    return exported_path


def _load_openvino_model(YOLO: Any, model_path: Path | None, weights_path: str) -> Any:
    """Load an OpenVINO detector or its original PyTorch weights."""
    if model_path is None:
        return YOLO(weights_path)
    model = YOLO(str(model_path), task="detect")
    model.overrides["batch"] = 1
    return model


def _load_vehicle_model(
    YOLO: Any, weights_path: Path, use_openvino: bool
) -> Any:
    """Prefer the base OpenVINO export on CPU and fall back to its .pt weights."""
    if not use_openvino:
        return YOLO(str(weights_path))

    exported_path: Path | None = None
    try:
        exported_path = _ensure_openvino_model(YOLO, weights_path)
        return _load_openvino_model(YOLO, exported_path, str(weights_path))
    except Exception:
        LOGGER.exception(
            "OpenVINO initialization failed for %s; falling back to PyTorch",
            weights_path,
        )
        partial_path = exported_path or weights_path.with_name(
            f"{weights_path.stem}_openvino_model"
        )
        if partial_path.is_dir():
            try:
                shutil.rmtree(partial_path)
            except OSError:
                pass
        return YOLO(str(weights_path))


def _tracker_requires_pytorch_for_reid() -> bool:
    """Native BoT-SORT ReID needs the PyTorch detector feature hook."""
    with TRACKER_CONFIG_PATH.open(encoding="utf-8") as tracker_file:
        tracker_config = yaml.safe_load(tracker_file) or {}
    return (
        tracker_config.get("tracker_type") == "botsort"
        and bool(tracker_config.get("with_reid"))
        and tracker_config.get("model") == "auto"
    )


def _count_persons_on_motorcycle(
    person_boxes: list[np.ndarray], motorcycle_box: np.ndarray
) -> int:
    """Count people with at least the minimum fraction of area inside the padded bike box."""
    return sum(
        _person_motorcycle_ioa(person, motorcycle_box)
        >= PERSON_MIN_MOTORCYCLE_IOA
        for person in person_boxes
    )


def _person_motorcycle_ioa(
    person_box: np.ndarray, motorcycle_box: np.ndarray
) -> float:
    """Return the fraction of a person box inside the padded motorcycle box."""
    bike_x1, bike_y1, bike_x2, bike_y2 = (
        float(value) for value in motorcycle_box
    )
    bike_width = max(0.0, bike_x2 - bike_x1)
    bike_height = max(0.0, bike_y2 - bike_y1)
    zone = (
        bike_x1 - 0.15 * bike_width,
        bike_y1 - 0.45 * bike_height,
        bike_x2 + 0.15 * bike_width,
        bike_y2,
    )
    person_area = max(
        0.0, float(person_box[2]) - float(person_box[0])
    ) * max(0.0, float(person_box[3]) - float(person_box[1]))
    if person_area == 0.0:
        return 0.0
    intersection_width = max(
        0.0,
        min(float(person_box[2]), zone[2])
        - max(float(person_box[0]), zone[0]),
    )
    intersection_height = max(
        0.0,
        min(float(person_box[3]), zone[3])
        - max(float(person_box[1]), zone[1]),
    )
    return intersection_width * intersection_height / person_area


def _nms_indices(
    boxes: list[np.ndarray], confidences: list[float], iou_threshold: float = 0.45
) -> list[int]:
    """Return indices of detections kept by OpenCV non-maximum suppression."""
    if not boxes:
        return []
    rectangles = [
        [
            int(box[0]),
            int(box[1]),
            max(1, int(box[2] - box[0])),
            max(1, int(box[3] - box[1])),
        ]
        for box in boxes
    ]
    kept = cv2.dnn.NMSBoxes(
        rectangles, confidences, score_threshold=0.0, nms_threshold=iou_threshold
    )
    return np.asarray(kept).reshape(-1).astype(int).tolist()


def _helmet_head_roles(
    head_detections: list[tuple[np.ndarray, int]],
    expected_direction: TravelDirection,
    previous_center: tuple[float, float] | None,
    current_center: tuple[float, float],
    person_boxes: list[np.ndarray] | None = None,
    motorcycle_box: np.ndarray | None = None,
) -> list[tuple[np.ndarray, int, str]]:
    """Label detected non-helmet heads by their rider's front/rear role."""
    if expected_direction == "Left to right":
        direction = (1.0, 0.0)
    elif expected_direction == "Right to left":
        direction = (-1.0, 0.0)
    elif expected_direction == "Top to bottom":
        direction = (0.0, 1.0)
    elif expected_direction == "Bottom to top":
        direction = (0.0, -1.0)
    elif previous_center is not None:
        delta_x = current_center[0] - previous_center[0]
        delta_y = current_center[1] - previous_center[1]
        direction = (
            (float(np.sign(delta_x)), 0.0)
            if abs(delta_x) >= abs(delta_y) and delta_x
            else (0.0, float(np.sign(delta_y)))
            if delta_y
            else (-1.0, 0.0)
        )
    else:
        direction = (-1.0, 0.0)

    head_projection = {
        index: (
            (float(box[0]) + float(box[2])) / 2.0 * direction[0]
            + (float(box[1]) + float(box[3])) / 2.0 * direction[1]
        )
        for index, (box, _) in enumerate(head_detections)
    }
    head_order = {
        index: rank
        for rank, index in enumerate(
            sorted(head_projection, key=head_projection.get, reverse=True)
        )
    }
    ordered_people: list[int] = []
    person_roles: dict[int, str] = {}
    if person_boxes:
        ordered_people = sorted(
            range(len(person_boxes)),
            key=lambda index: (
                (float(person_boxes[index][0]) + float(person_boxes[index][2]))
                / 2.0
                * direction[0]
                + (float(person_boxes[index][1]) + float(person_boxes[index][3]))
                / 2.0
                * direction[1]
            ),
            reverse=True,
        )
        person_roles = {
            person_index: (
                VIOLATION_HELMETLESS
                if rank == 0
                else VIOLATION_PILLION_HELMETLESS
            )
            for rank, person_index in enumerate(ordered_people)
        }

    matched_people: dict[int, int] = {}
    if person_boxes:
        person_matches: list[tuple[float, float, int, int]] = []
        for head_index, (box, _) in enumerate(head_detections):
            head_center_x = (float(box[0]) + float(box[2])) / 2.0
            head_center_y = (float(box[1]) + float(box[3])) / 2.0
            head_area = max(
                1.0, float(box[2] - box[0]) * float(box[3] - box[1])
            )
            for person_index, person in enumerate(person_boxes):
                person_height = max(1.0, float(person[3] - person[1]))
                head_region = (
                    float(person[0]),
                    float(person[1]) - 0.05 * person_height,
                    float(person[2]),
                    float(person[1]) + 0.45 * person_height,
                )
                overlap = max(
                    0.0,
                    min(float(box[2]), head_region[2])
                    - max(float(box[0]), head_region[0]),
                ) * max(
                    0.0,
                    min(float(box[3]), head_region[3])
                    - max(float(box[1]), head_region[1]),
                )
                head_center_in_region = (
                    head_region[0] <= head_center_x <= head_region[2]
                    and head_region[1] <= head_center_y <= head_region[3]
                )
                if overlap <= 0 and not head_center_in_region:
                    continue
                person_center_x = (
                    float(person[0]) + float(person[2])
                ) / 2.0
                person_head_y = float(person[1]) + 0.15 * person_height
                normalized_distance = float(
                    np.hypot(
                        (head_center_x - person_center_x)
                        / max(1.0, float(person[2] - person[0])),
                        (head_center_y - person_head_y) / person_height,
                    )
                )
                person_matches.append(
                    (
                        -overlap / head_area,
                        normalized_distance,
                        head_index,
                        person_index,
                    )
                )
        used_heads: set[int] = set()
        used_people: set[int] = set()
        for _, _, head_index, person_index in sorted(person_matches):
            if head_index in used_heads or person_index in used_people:
                continue
            matched_people[head_index] = person_index
            used_heads.add(head_index)
            used_people.add(person_index)

    num_people = len(person_boxes or [])
    roles: list[tuple[np.ndarray, int, str]] = []
    for index, (box, class_id) in enumerate(head_detections):
        matching_person = matched_people.get(index)
        if num_people <= 1 and len(head_detections) == 1:
            role = VIOLATION_HELMETLESS
        elif matching_person is not None:
            role = person_roles[matching_person]
        else:
            role = (
                VIOLATION_HELMETLESS
                if head_order[index] == 0
                else VIOLATION_PILLION_HELMETLESS
            )
        if (
            len(head_detections) == 1
            and num_people >= 2
            and motorcycle_box is not None
        ):
            bike_cx = (float(motorcycle_box[0]) + float(motorcycle_box[2])) / 2.0
            bike_cy = (float(motorcycle_box[1]) + float(motorcycle_box[3])) / 2.0
            bike_proj = bike_cx * direction[0] + bike_cy * direction[1]
            if head_projection[index] < bike_proj:
                role = VIOLATION_PILLION_HELMETLESS
        roles.append((box, class_id, role))
    return roles


def _helmet_violation_allowed(violation_type: str, rider_count: int) -> bool:
    return (
        violation_type != VIOLATION_PILLION_HELMETLESS
        or rider_count >= 2
    )


def _is_wrong_way_motion(
    previous: tuple[float, float] | None,
    current: tuple[float, float],
    expected_direction: TravelDirection,
    minimum_movement: float = 2.0,
) -> bool:
    """Return whether a tracked object moved against the configured direction."""
    if previous is None:
        return False
    delta_x = current[0] - previous[0]
    delta_y = current[1] - previous[1]
    if expected_direction == "Left to right":
        return delta_x <= -minimum_movement
    if expected_direction == "Right to left":
        return delta_x >= minimum_movement
    if expected_direction == "Top to bottom":
        return delta_y <= -minimum_movement
    if expected_direction == "Bottom to top":
        return delta_y >= minimum_movement
    return False


def _is_wrong_way_window(
    centers: deque[tuple[float, float]],
    expected_direction: TravelDirection,
) -> bool:
    if len(centers) < WRONG_WAY_CENTER_WINDOW:
        return False
    return _is_wrong_way_motion(
        centers[0],
        centers[-1],
        expected_direction,
        minimum_movement=WRONG_WAY_MIN_DISPLACEMENT,
    )


class TrafficViolationPipeline:
    """Process frames and still images with YOLO, BoT-SORT, and rule evaluation."""

    def __init__(
        self,
        *,
        database: ViolationDatabase | None = None,
        model_path: str | Path = DEFAULT_MODEL,
        helmet_model_path: str | Path = HELMET_MODEL_PATH,
        confidence: float = DEFAULT_CONFIDENCE,
        stop_line_y: float = DEFAULT_STOP_LINE_Y,
        enable_helmet_detection: bool = True,
        enable_triple_riding_detection: bool = True,
        enable_red_light_detection: bool = True,
        signal_override: SignalOverride = "Auto",
        expected_travel_direction: TravelDirection = "Auto (Majority flow)",
        evidence_dir: str | Path = EVIDENCE_DIR,
    ) -> None:
        self.database = database or ViolationDatabase(evidence_dir=evidence_dir)
        self.model_path = str(model_path)
        self.helmet_model_path = Path(helmet_model_path)
        self.confidence = confidence
        self.stop_line_y = float(np.clip(stop_line_y, 0.0, 1.0))
        self.enable_helmet_detection = enable_helmet_detection
        self.enable_triple_riding_detection = enable_triple_riding_detection
        self.enable_red_light_detection = enable_red_light_detection
        self.signal_override = signal_override
        self.expected_travel_direction = expected_travel_direction
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.video_session_id = uuid4().hex

        from ultralytics import YOLO
        import torch

        self.use_openvino = (
            not torch.cuda.is_available()
            and not _tracker_requires_pytorch_for_reid()
        )
        self.openvino_model_paths: dict[Path, Path] = {}
        self.vehicle_model = _load_vehicle_model(
            YOLO, Path(self.model_path), self.use_openvino
        )
        if self.use_openvino and USE_OPENVINO_FOR_CUSTOM_MODELS:
            custom_paths = [
                path
                for path in (self.helmet_model_path, PLATE_MODEL_PATH)
                if path.is_file()
            ]
            for weights_path in custom_paths:
                try:
                    self.openvino_model_paths[weights_path.resolve()] = (
                        _ensure_openvino_model(YOLO, weights_path)
                    )
                except Exception:
                    LOGGER.exception(
                        "Could not export custom model %s; using its PyTorch weights",
                        weights_path,
                    )
        self.helmet_model: Any | None = None
        if self.helmet_model_path.is_file():
            try:
                helmet_openvino_path = self.openvino_model_paths.get(
                    self.helmet_model_path.resolve()
                )
                if helmet_openvino_path is None:
                    candidate_model = YOLO(str(self.helmet_model_path))
                else:
                    try:
                        candidate_model = _load_openvino_model(
                            YOLO,
                            helmet_openvino_path,
                            str(self.helmet_model_path),
                        )
                    except Exception:
                        LOGGER.exception(
                            "Could not load OpenVINO helmet model; "
                            "using PyTorch weights"
                        )
                        candidate_model = YOLO(str(self.helmet_model_path))
                model_names = getattr(candidate_model, "names", {})
                no_helmet_ids = _no_helmet_class_ids(model_names)
                head_ids = _helmet_head_class_ids(model_names)
                if (
                    len(model_names) == 2
                    and NO_HELMET_CLASS_ID in no_helmet_ids
                    and HELMET_CLASS_ID in head_ids
                ):
                    self.helmet_model = candidate_model
                    LOGGER.info(
                        "Two-class helmet model loaded from %s with helmet "
                        "class IDs %s and non-helmet class ID %s",
                        self.helmet_model_path,
                        sorted(head_ids),
                        NO_HELMET_CLASS_ID,
                    )
                else:
                    LOGGER.error(
                        "Helmet model at %s must have exactly two classes "
                        "including helmet class %s and non-helmet class %s; names=%s",
                        self.helmet_model_path,
                        HELMET_CLASS_ID,
                        NO_HELMET_CLASS_ID,
                        model_names,
                    )
            except (OSError, RuntimeError) as error:
                LOGGER.exception("Unable to load helmet model: %s", error)
        else:
            LOGGER.info(
                "Helmet model not found at %s; helmetless rule has no model detections",
                self.helmet_model_path,
            )

        self.plate_reader = PlateReader(PLATE_MODEL_PATH)
        self.logged_track_violations: dict[tuple[int, str], int] = {}
        self.session_violation_keys: set[tuple[int, str]] = set()
        self.plate_refresh_last_frame: dict[int, int] = {}
        self.previous_anchor_y: dict[int, float] = {}
        self.previous_centers: dict[int, tuple[float, float]] = {}
        self.tracker_vehicle_type: dict[int, str] = {}
        self.triple_riding_history: dict[int, deque[tuple[int, bool]]] = {}
        self.wrong_way_center_history: dict[int, deque[tuple[float, float]]] = {}
        self.wrong_way_vote_history: dict[int, deque[bool]] = {}
        self.traffic_flow_votes: dict[str, int] = {
            "Left to right": 0,
            "Right to left": 0,
            "Top to bottom": 0,
            "Bottom to top": 0,
        }
        self.inferred_travel_direction: TravelDirection | None = None
        self.frame_number = 0
        self.last_helmet_boxes: list[np.ndarray] = []
        self.last_head_boxes: list[np.ndarray] = []
        self.last_head_detections_by_motorcycle: dict[
            int, list[tuple[np.ndarray, int]]
        ] = {}
        self.plate_frame_buffers: dict[
            int, list[tuple[float, np.ndarray, float | None, float]]
        ] = {}
        self.last_tracker_seen_frame: dict[int, int] = {}
        self.motorcycle_track_aliases: dict[int, int] = {}
        self.motorcycle_track_states: dict[int, _MotorcycleTrackState] = {}
        self.track_age: dict[int, int] = {}
        self.violation_candidate_streaks: dict[
            tuple[int, str], tuple[int, int]
        ] = {}
        self.track_motion: dict[int, _TrackMotionState] = {}
        self.recent_violation_memory: list[_RecentViolation] = []
        self.linked_track_violations: dict[tuple[int, str], int] = {}
        self._botsort_reid_status_checked = False
        self.last_frame_time = time.perf_counter()
        self.fps = 0.0

    def can_log_violation(self, track_id: int, violation_type: str) -> bool:
        """Gate a violation permanently by session/track/type before insert."""
        key = (int(track_id), violation_type)
        if not hasattr(self, "session_violation_keys"):
            self.session_violation_keys = set()
        if key in self.session_violation_keys:
            return False
        if self.database.has_session_violation(
            tracker_id=key[0],
            violation_type=violation_type,
            session_id=self.video_session_id,
        ):
            self.session_violation_keys.add(key)
            return False
        return True

    def _update_violation_candidate_streaks(
        self, events: list[tuple[int, str, str, np.ndarray]]
    ) -> set[tuple[int, str]]:
        """Return track/type keys seen across recent frames (tolerates 1-frame flicker)."""
        if not hasattr(self, "violation_candidate_streaks"):
            self.violation_candidate_streaks = {}
        current_keys = {
            (int(track_id), violation_type)
            for track_id, violation_type, _, _ in events
        }
        for key, (last_frame, _) in list(
            self.violation_candidate_streaks.items()
        ):
            if self.frame_number - last_frame > 2:
                self.violation_candidate_streaks.pop(key, None)

        ready: set[tuple[int, str]] = set()
        for key in current_keys:
            previous = self.violation_candidate_streaks.get(key)
            streak = (
                previous[1] + 1
                if previous is not None and self.frame_number - previous[0] <= 2
                else 1
            )
            self.violation_candidate_streaks[key] = (self.frame_number, streak)
            if streak >= VIOLATION_STREAK_REQUIRED_FRAMES:
                ready.add(key)
        return ready

    def _can_record_violation_event(
        self,
        tracker_id: int,
        violation_type: str,
        vehicle_type: str,
        box: np.ndarray,
    ) -> bool:
        """Apply the shared track/type and frame-based spatial deduplication gate."""
        if not self.can_log_violation(tracker_id, violation_type):
            return False
        if vehicle_type != "motorcycle":
            return True
        recent = self._find_recent_spatial_duplicate(
            violation_type, box, tracker_id=tracker_id
        )
        if recent is None:
            return True
        self._link_duplicate_track(tracker_id, violation_type, recent)
        return False

    def _update_and_resolve_travel_direction(
        self,
        tracked_boxes: np.ndarray,
        tracker_ids: np.ndarray,
    ) -> TravelDirection:
        """Use manual direction immediately, or infer majority direction from all vehicles."""
        if self.expected_travel_direction != "Auto (Majority flow)":
            return self.expected_travel_direction

        for box, raw_tracker_id in zip(tracked_boxes, tracker_ids):
            tracker_id = int(raw_tracker_id)
            if tracker_id < 0:
                continue
            previous_center = self.previous_centers.get(tracker_id)
            if previous_center is None:
                continue
            cx = float(box[0] + box[2]) / 2.0
            cy = float(box[1] + box[3]) / 2.0
            dx = cx - previous_center[0]
            dy = cy - previous_center[1]
            if abs(dx) < 2.0 and abs(dy) < 2.0:
                continue
            if abs(dx) >= abs(dy):
                direction = "Left to right" if dx > 0 else "Right to left"
            else:
                direction = "Top to bottom" if dy > 0 else "Bottom to top"
            self.traffic_flow_votes[direction] += 1

        total_votes = sum(self.traffic_flow_votes.values())
        if total_votes >= AUTO_FLOW_MIN_SAMPLES:
            dominant_dir, dominant_votes = max(
                self.traffic_flow_votes.items(), key=lambda item: item[1]
            )
            if dominant_votes / total_votes >= AUTO_FLOW_MIN_RATIO:
                self.inferred_travel_direction = dominant_dir  # type: ignore[assignment]

        return self.inferred_travel_direction or "Off"

    def process_image(self, frame: np.ndarray) -> ProcessingResult:
        """Evaluate static violations (helmet, pillion, triple-riding, ANPR) on a single image."""
        if frame is None or frame.size == 0:
            raise ValueError("Input image is empty")
        self.frame_number += 1
        orig_frame = frame
        height, width = orig_frame.shape[:2]
        annotated = orig_frame.copy()
        inference_frame, scale_x, scale_y = _resize_for_inference(orig_frame)
        inference_height = inference_frame.shape[0]
        crop_top = min(
            int(inference_height * ROI_TOP_CROP),
            max(inference_height - 1, 0),
        )
        road_roi = inference_frame[crop_top:, :]
        result = self.vehicle_model.predict(
            road_roi,
            conf=min(self.confidence, 0.25),
            verbose=False,
            batch=1,
            imgsz=MODEL_IMGSZ,
            classes=[0, *VEHICLE_CLASS_IDS, TRAFFIC_LIGHT_CLASS_ID],
        )[0]
        detected_boxes, detected_class_ids, _ = self._tracked_vehicle_arrays(
            result, crop_top, scale_x=scale_x, scale_y=scale_y
        )
        pseudo_ids = np.arange(1, len(detected_boxes) + 1, dtype=int)
        motorcycle_tracks = [
            (box, int(pseudo_id))
            for box, class_id, pseudo_id in zip(
                detected_boxes, detected_class_ids, pseudo_ids
            )
            if int(class_id) == 3
        ]
        person_boxes = self._person_boxes(
            result,
            crop_top,
            PERSON_CONF_THRESHOLD,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        motorcycle_person_boxes = _assign_person_boxes_to_motorcycles(
            person_boxes,
            [box for box, _ in motorcycle_tracks],
            [pseudo_id for _, pseudo_id in motorcycle_tracks],
        )
        self.last_helmet_boxes = self._detect_no_helmet(
            orig_frame,
            [box for box, _ in motorcycle_tracks],
            [pseudo_id for _, pseudo_id in motorcycle_tracks],
        )
        events: list[tuple[int, str, str, np.ndarray]] = []
        for index, box in enumerate(detected_boxes):
            pseudo_id = int(pseudo_ids[index])
            class_id = int(detected_class_ids[index])
            vehicle_type = VEHICLE_CLASS_IDS.get(class_id, "vehicle")
            x1, y1, x2, y2 = (int(value) for value in box)
            rider_count = 0

            if vehicle_type == "motorcycle":
                person_boxes_for_motorcycle = motorcycle_person_boxes.get(
                    pseudo_id, []
                )
                head_detections = (
                    self.last_head_detections_by_motorcycle.get(pseudo_id, [])
                )
                rider_count = max(
                    len(person_boxes_for_motorcycle), len(head_detections)
                )
                if self.enable_triple_riding_detection and rider_count >= 3:
                    events.append(
                        (pseudo_id, VIOLATION_TRIPLE_RIDING, vehicle_type, box)
                    )

                img_direction: TravelDirection = (
                    "Right to left"
                    if self.expected_travel_direction in ("Auto (Majority flow)", "Off")
                    and (x1 + x2) / 2.0 < width / 2.0
                    else "Left to right"
                    if self.expected_travel_direction in ("Auto (Majority flow)", "Off")
                    else self.expected_travel_direction
                )
                helmet_roles = _helmet_head_roles(
                    head_detections,
                    img_direction,
                    None,
                    ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    person_boxes_for_motorcycle,
                    box,
                )
                for helmet_box, h_class_id, helmet_label in helmet_roles:
                    if (
                        h_class_id != NO_HELMET_CLASS_ID
                        or not _helmet_violation_allowed(
                            helmet_label, rider_count
                        )
                    ):
                        continue
                    helmet_x1, helmet_y1 = (int(value) for value in helmet_box[:2])
                    cv2.putText(
                        annotated,
                        helmet_label,
                        (helmet_x1, max(20, helmet_y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        2,
                    )
                    if self.enable_helmet_detection:
                        events.append(
                            (pseudo_id, helmet_label, vehicle_type, box)
                        )

            label = f"{vehicle_type} #{pseudo_id}"
            if vehicle_type == "motorcycle":
                label += f" | Riders: {rider_count}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (60, 210, 80), 2)
            cv2.putText(
                annotated, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 210, 80), 2,
            )

        new_violations: list[dict[str, Any]] = []
        for pseudo_id, violation_type, vehicle_type, box in events:
            violation_key = (pseudo_id, violation_type)
            if not self.can_log_violation(pseudo_id, violation_type):
                continue
            record = self._record_violation(
                orig_frame,
                annotated,
                pseudo_id,
                violation_type,
                vehicle_type,
                box,
                [],
            )
            self.session_violation_keys.add(violation_key)
            if record is not None:
                self.logged_track_violations[violation_key] = int(record["id"])
                new_violations.append(record)

        total = len(self.logged_track_violations)
        return ProcessingResult(annotated, 0.0, total, "IMAGE", new_violations)

    def process_frame(self, frame: np.ndarray) -> ProcessingResult:
        """Detect, track, evaluate rules, persist new events, and annotate a video frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty")
        self.frame_number += 1
        orig_frame = frame
        height, width = orig_frame.shape[:2]
        annotated = orig_frame.copy()
        inference_frame, scale_x, scale_y = _resize_for_inference(orig_frame)
        inference_height = inference_frame.shape[0]
        crop_top = min(
            int(inference_height * ROI_TOP_CROP),
            max(inference_height - 1, 0),
        )
        if self.enable_red_light_detection and self.signal_override == "Auto":
            crop_top = 0  # traffic lights usually sit in the top of the frame
        road_roi = inference_frame[crop_top:, :]
        # Persistent tracking gives each motorcycle a stable ID across frames.
        result = self.vehicle_model.track(
            road_roi,
            conf=min(self.confidence, 0.25),
            verbose=False,
            batch=1,
            imgsz=MODEL_IMGSZ,
            classes=[0, *VEHICLE_CLASS_IDS, TRAFFIC_LIGHT_CLASS_ID],
            persist=True,
            tracker=str(TRACKER_CONFIG_PATH),
        )[0]
        self._warn_if_botsort_reid_unavailable()
        tracked_boxes, tracked_class_ids, tracker_ids = (
            self._tracked_vehicle_arrays(
                result, crop_top, scale_x=scale_x, scale_y=scale_y
            )
        )
        tracker_ids = self._stabilize_motorcycle_tracker_ids(
            tracked_boxes, tracked_class_ids, tracker_ids
        )
        self._update_active_track_state(tracked_boxes, tracker_ids)
        self._update_recent_violation_positions()
        motorcycle_tracks = [
            (box, int(tracker_id))
            for box, class_id, tracker_id in zip(
                tracked_boxes, tracked_class_ids, tracker_ids
            )
            if int(class_id) == 3 and int(tracker_id) >= 0
        ]
        person_boxes = self._person_boxes(
            result,
            crop_top,
            PERSON_CONF_THRESHOLD,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        motorcycle_person_boxes = _assign_person_boxes_to_motorcycles(
            person_boxes,
            [box for box, _ in motorcycle_tracks],
            [tracker_id for _, tracker_id in motorcycle_tracks],
        )
        self.last_helmet_boxes = self._detect_no_helmet(
            orig_frame,
            [box for box, _ in motorcycle_tracks],
            [tracker_id for _, tracker_id in motorcycle_tracks],
        )
        for box, class_id, raw_tracker_id in zip(
            tracked_boxes, tracked_class_ids, tracker_ids
        ):
            tracker_id = int(raw_tracker_id)
            if tracker_id < 0:
                continue
            self.last_tracker_seen_frame[tracker_id] = self.frame_number
            center_y = float(box[1] + box[3]) / 2.0
            previous_center = self.previous_centers.get(tracker_id)
            vertical_motion = (
                center_y - previous_center[1]
                if previous_center is not None
                else None
            )
            self._buffer_plate_frame(
                orig_frame,
                tracker_id,
                box,
                vertical_motion=vertical_motion,
                is_motorcycle=(int(class_id) == 3),
            )
            self._refresh_plate_record(tracker_id)
        for tracker_id, last_seen in list(self.last_tracker_seen_frame.items()):
            if self.frame_number - last_seen >= 10:
                self.triple_riding_history.pop(tracker_id, None)
                self.wrong_way_center_history.pop(tracker_id, None)
                self.wrong_way_vote_history.pop(tracker_id, None)
            if self.frame_number - last_seen > TRACKER_LOST_BUFFER:
                self.last_tracker_seen_frame.pop(tracker_id, None)
                self.plate_frame_buffers.pop(tracker_id, None)
                self.track_age.pop(tracker_id, None)
                self.track_motion.pop(tracker_id, None)
        signal_state = self._signal_state(
            orig_frame,
            result,
            crop_top,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        active_travel_direction = self._update_and_resolve_travel_direction(
            tracked_boxes, tracker_ids
        )
        events: list[tuple[int, str, str, np.ndarray]] = []
        for index, box in enumerate(tracked_boxes):
            tracker_id = int(tracker_ids[index])
            if tracker_id < 0:
                continue
            class_id = int(tracked_class_ids[index])
            vehicle_type = VEHICLE_CLASS_IDS.get(class_id, "vehicle")
            self.tracker_vehicle_type[tracker_id] = vehicle_type
            x1, y1, x2, y2 = (int(value) for value in box)
            bottom_anchor = float(y2)
            normalized_anchor = bottom_anchor / max(height, 1)
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            previous_center = self.previous_centers.get(tracker_id)
            rider_count = 0

            if vehicle_type == "motorcycle":
                person_boxes_for_motorcycle = motorcycle_person_boxes.get(
                    tracker_id, []
                )
                head_detections = (
                    self.last_head_detections_by_motorcycle.get(tracker_id, [])
                )
                person_count = len(person_boxes_for_motorcycle)
                head_count = len(head_detections)
                rider_count = max(person_count, head_count)
                triple_history = self.triple_riding_history.setdefault(
                    tracker_id, deque(maxlen=10)
                )
                while (
                    triple_history
                    and self.frame_number - triple_history[0][0] >= 10
                ):
                    triple_history.popleft()
                triple_history.append((self.frame_number, rider_count >= 3))
                if (
                    self.enable_triple_riding_detection
                    and sum(is_triple_riding for _, is_triple_riding in triple_history)
                    >= 4
                ):
                    events.append(
                        (tracker_id, VIOLATION_TRIPLE_RIDING, vehicle_type, box)
                    )

                helmet_roles = _helmet_head_roles(
                    head_detections,
                    active_travel_direction,
                    previous_center,
                    center,
                    person_boxes_for_motorcycle,
                    box,
                )
                for helmet_box, h_class_id, helmet_label in helmet_roles:
                    if (
                        h_class_id != NO_HELMET_CLASS_ID
                        or not _helmet_violation_allowed(
                            helmet_label, rider_count
                        )
                    ):
                        continue
                    helmet_x1, helmet_y1 = (int(value) for value in helmet_box[:2])
                    cv2.putText(
                        annotated,
                        helmet_label,
                        (helmet_x1, max(20, helmet_y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        2,
                    )
                if self.enable_helmet_detection:
                    for _, h_class_id, helmet_label in helmet_roles:
                        if (
                            h_class_id != NO_HELMET_CLASS_ID
                            or not _helmet_violation_allowed(
                                helmet_label, rider_count
                            )
                        ):
                            continue
                        events.append(
                            (tracker_id, helmet_label, vehicle_type, box)
                        )

                center_history = self.wrong_way_center_history.setdefault(
                    tracker_id, deque(maxlen=WRONG_WAY_CENTER_WINDOW)
                )
                center_history.append(center)
                if active_travel_direction != "Off":
                    vote_history = self.wrong_way_vote_history.setdefault(
                        tracker_id, deque(maxlen=WRONG_WAY_VOTE_WINDOW)
                    )
                    vote_history.append(
                        _is_wrong_way_window(
                            center_history, active_travel_direction
                        )
                    )
                    if sum(vote_history) >= WRONG_WAY_REQUIRED_VOTES:
                        events.append(
                            (tracker_id, VIOLATION_WRONG_WAY, vehicle_type, box)
                        )
            self.previous_centers[tracker_id] = center

            crossed_line = (
                tracker_id in self.previous_anchor_y
                and self.previous_anchor_y[tracker_id] < self.stop_line_y
                and normalized_anchor >= self.stop_line_y
            )
            if (
                self.enable_red_light_detection
                and signal_state == "RED"
                and vehicle_type in VEHICLE_CLASS_IDS.values()
                and crossed_line
            ):
                events.append((tracker_id, VIOLATION_RED_LIGHT, vehicle_type, box))
            self.previous_anchor_y[tracker_id] = normalized_anchor

            label = f"{vehicle_type} #{tracker_id}"
            if vehicle_type == "motorcycle":
                label += f" | Riders: {rider_count}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (60, 210, 80), 2)
            cv2.putText(
                annotated, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 210, 80), 2,
            )

        ready_violation_keys = self._update_violation_candidate_streaks(events)
        new_violations: list[dict[str, Any]] = []
        for tracker_id, violation_type, vehicle_type, box in events:
            if self.track_age.get(tracker_id, 0) < MIN_TRACK_AGE:
                continue
            violation_key = (tracker_id, violation_type)
            if violation_key not in ready_violation_keys:
                continue
            if not self._can_record_violation_event(
                tracker_id,
                violation_type,
                vehicle_type,
                box,
            ):
                continue
            record = self._record_violation(
                orig_frame,
                annotated,
                tracker_id,
                violation_type,
                vehicle_type,
                box,
                self.plate_frame_buffers.get(tracker_id, []),
            )
            if record is not None:
                self.session_violation_keys.add(violation_key)
                self.logged_track_violations[violation_key] = int(
                    record["id"]
                )
                self.plate_refresh_last_frame[tracker_id] = self.frame_number
                new_violations.append(record)
                if vehicle_type == "motorcycle":
                    motion = self.track_motion[tracker_id]
                    self.recent_violation_memory.append(
                        _RecentViolation(
                            violation_type=violation_type,
                            last_frame=self.frame_number,
                            last_cx=motion.cx,
                            last_cy=motion.cy,
                            vx_per_frame=motion.vx_per_frame,
                            vy_per_frame=motion.vy_per_frame,
                            track_id=tracker_id,
                            record_id=int(record["id"]),
                            box_width=motion.box_width,
                            logged_frame=self.frame_number,
                        )
                    )
            else:
                self.session_violation_keys.add(violation_key)

        line_y = int(self.stop_line_y * height)
        cv2.line(annotated, (0, line_y), (width, line_y), (0, 0, 255), 3)
        dir_label = (
            f"Auto->{active_travel_direction}"
            if self.expected_travel_direction == "Auto (Majority flow)"
            else self.expected_travel_direction
        )
        cv2.putText(
            annotated,
            f"Signal: {signal_state} | Flow: {dir_label} | FPS: {self.fps:.1f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if signal_state == "RED" else (0, 220, 0),
            2,
        )
        now = time.perf_counter()
        elapsed = now - self.last_frame_time
        if elapsed > 0:
            instantaneous_fps = 1.0 / elapsed
            self.fps = instantaneous_fps if self.fps == 0 else (
                0.85 * self.fps + 0.15 * instantaneous_fps
            )
        self.last_frame_time = now
        total = len(self.logged_track_violations)
        return ProcessingResult(annotated, self.fps, total, signal_state, new_violations)

    def _warn_if_botsort_reid_unavailable(self) -> None:
        """Report when the installed Ultralytics build ignores configured ReID."""
        if getattr(self, "_botsort_reid_status_checked", False):
            return
        self._botsort_reid_status_checked = True
        predictor = getattr(self.vehicle_model, "predictor", None)
        trackers = getattr(predictor, "trackers", [])
        if any(
            getattr(getattr(tracker, "args", None), "with_reid", False)
            and getattr(tracker, "encoder", None) is None
            for tracker in trackers
        ):
            LOGGER.warning(
                "BoT-SORT ReID is enabled in %s, but the installed Ultralytics "
                "build did not initialize a ReID encoder. Appearance matching "
                "is inactive; the pipeline's motion-based duplicate fallback "
                "remains enabled.",
                TRACKER_CONFIG_PATH,
            )

    def _buffer_plate_frame(
        self,
        frame: np.ndarray,
        tracker_id: int,
        box: np.ndarray,
        *,
        vertical_motion: float | None = None,
        is_motorcycle: bool = False,
    ) -> None:
        """Keep sharp, padded lower-chassis vehicle crops and direction for OCR."""
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in box)
        box_width = max(1, x2 - x1)
        box_height = max(1, y2 - y1)
        crop_x1 = int(np.clip(x1 - round(box_width * 0.05), 0, width - 1))
        top_offset = round(box_height * 0.38) if is_motorcycle else -round(box_height * 0.12)
        crop_y1 = int(np.clip(y1 + top_offset, 0, height - 1))
        crop_x2 = int(np.clip(x2 + round(box_width * 0.05), crop_x1 + 1, width))
        crop_y2 = int(np.clip(y2 + round(box_height * 0.03), crop_y1 + 1, height))
        vehicle_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        if vehicle_crop.size == 0:
            return
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        aspect_ratio = box_width / max(1, crop_y2 - crop_y1)
        buffered_frames = self.plate_frame_buffers.setdefault(tracker_id, [])
        buffered_frames.append(
            (sharpness, vehicle_crop, vertical_motion, aspect_ratio)
        )
        buffered_frames.sort(key=lambda item: item[0], reverse=True)
        del buffered_frames[MAX_OCR_FRAMES_PER_TRACKER:]

    def _tracked_vehicle_arrays(
        self,
        result: Any,
        y_offset: int = 0,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return (
                np.empty((0, 4), dtype=float),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=int),
            )
        xyxy = boxes.xyxy.detach().cpu().numpy().copy()
        xyxy[:, [0, 2]] *= scale_x
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] + y_offset) * scale_y
        confidence = boxes.conf.detach().cpu().numpy()
        class_id = boxes.cls.detach().cpu().numpy().astype(int)
        raw_tracker_ids = getattr(boxes, "id", None)
        tracker_ids = (
            raw_tracker_ids.detach().cpu().numpy().astype(int)
            if raw_tracker_ids is not None
            else np.full(len(boxes), -1, dtype=int)
        )
        mask = np.isin(class_id, list(VEHICLE_CLASS_IDS)) & (
            confidence >= self.confidence
        )
        widths = xyxy[:, 2] - xyxy[:, 0]
        heights = xyxy[:, 3] - xyxy[:, 1]
        merged_motorcycle_boxes = (class_id == 3) & (widths > heights * 1.8)
        mask &= ~merged_motorcycle_boxes
        return xyxy[mask], class_id[mask], tracker_ids[mask]

    def _update_active_track_state(
        self,
        boxes: np.ndarray,
        tracker_ids: np.ndarray,
    ) -> None:
        """Advance maturity and per-frame motion estimates once for each active track."""
        seen_ids: set[int] = set()
        for box, raw_tracker_id in zip(boxes, tracker_ids):
            tracker_id = int(raw_tracker_id)
            if tracker_id < 0 or tracker_id in seen_ids:
                continue
            seen_ids.add(tracker_id)
            cx = float(box[0] + box[2]) / 2.0
            cy = float(box[1] + box[3]) / 2.0
            box_width = max(1.0, float(box[2] - box[0]))
            previous = self.track_motion.get(tracker_id)
            vx_per_frame = vy_per_frame = 0.0
            if previous is not None:
                frame_delta = self.frame_number - previous.last_seen_frame
                if 0 < frame_delta <= SPATIAL_DEDUP_MAX_FRAMES:
                    vx_per_frame = (cx - previous.cx) / frame_delta
                    vy_per_frame = (cy - previous.cy) / frame_delta
            self.track_age[tracker_id] = self.track_age.get(tracker_id, 0) + 1
            self.track_motion[tracker_id] = _TrackMotionState(
                last_seen_frame=self.frame_number,
                cx=cx,
                cy=cy,
                vx_per_frame=vx_per_frame,
                vy_per_frame=vy_per_frame,
                box_width=box_width,
            )

    def _update_recent_violation_positions(self) -> None:
        """Refresh recent violation motion from active tracks or frame extrapolation."""
        retained: list[_RecentViolation] = []
        for recent in self.recent_violation_memory:
            if self.frame_number - recent.logged_frame > SPATIAL_DEDUP_MAX_FRAMES:
                continue
            motion = self.track_motion.get(recent.track_id)
            if motion is not None and motion.last_seen_frame == self.frame_number:
                recent.last_cx = motion.cx
                recent.last_cy = motion.cy
                recent.vx_per_frame = motion.vx_per_frame
                recent.vy_per_frame = motion.vy_per_frame
                recent.box_width = motion.box_width
                recent.last_frame = self.frame_number
            else:
                frame_delta = max(0, self.frame_number - recent.last_frame)
                recent.last_cx += recent.vx_per_frame * frame_delta
                recent.last_cy += recent.vy_per_frame * frame_delta
                recent.last_frame = self.frame_number
            retained.append(recent)
        self.recent_violation_memory = retained

    def _find_recent_spatial_duplicate(
        self,
        violation_type: str,
        box: np.ndarray,
        tracker_id: int | None = None,
    ) -> _RecentViolation | None:
        """Find a same-type motorcycle violation at its predicted recent frame position."""
        cx = float(box[0] + box[2]) / 2.0
        cy = float(box[1] + box[3]) / 2.0
        box_width = max(1.0, float(box[2] - box[0]))
        current_motion = (
            self.track_motion.get(tracker_id) if tracker_id is not None else None
        )
        matches: list[tuple[float, _RecentViolation]] = []
        for recent in self.recent_violation_memory:
            age_frames = self.frame_number - recent.logged_frame
            if (
                recent.violation_type != violation_type
                or not 0 <= age_frames <= SPATIAL_DEDUP_MAX_FRAMES
            ):
                continue
            if (
                current_motion is not None
                and abs(current_motion.vx_per_frame) > 0.5
                and abs(recent.vx_per_frame) > 0.5
                and np.sign(current_motion.vx_per_frame)
                != np.sign(recent.vx_per_frame)
            ):
                continue
            frame_delta = max(0, self.frame_number - recent.last_frame)
            predicted_x = recent.last_cx + recent.vx_per_frame * frame_delta
            predicted_y = recent.last_cy + recent.vy_per_frame * frame_delta
            distance = float(np.hypot(cx - predicted_x, cy - predicted_y))
            maximum_distance = max(
                SPATIAL_DEDUP_MIN_DISTANCE,
                2.2 * max(box_width, recent.box_width),
            )
            if distance <= maximum_distance:
                matches.append((distance, recent))
        return min(matches, key=lambda match: match[0])[1] if matches else None

    def _link_duplicate_track(
        self,
        tracker_id: int,
        violation_type: str,
        recent: _RecentViolation,
    ) -> None:
        """Associate a switched ID with an existing record without inserting."""
        violation_key = (tracker_id, violation_type)
        self.linked_track_violations[violation_key] = recent.record_id
        if not hasattr(self, "session_violation_keys"):
            self.session_violation_keys = set()
        self.session_violation_keys.add(violation_key)
        recent.track_id = tracker_id
        motion = self.track_motion.get(tracker_id)
        if motion is not None:
            recent.last_cx = motion.cx
            recent.last_cy = motion.cy
            recent.vx_per_frame = motion.vx_per_frame
            recent.vy_per_frame = motion.vy_per_frame
            recent.box_width = motion.box_width
            recent.last_frame = motion.last_seen_frame

    def _stabilize_motorcycle_tracker_ids(
        self,
        boxes: np.ndarray,
        class_ids: np.ndarray,
        tracker_ids: np.ndarray,
    ) -> np.ndarray:
        """Keep a motorcycle's application ID through brief BoT-SORT ID switches."""
        stable_ids = tracker_ids.copy()
        motorcycle_indices = [
            index
            for index, (class_id, tracker_id) in enumerate(
                zip(class_ids, tracker_ids)
            )
            if int(class_id) == 3 and int(tracker_id) >= 0
        ]
        if not motorcycle_indices:
            return stable_ids

        used_stable_ids: set[int] = set()
        new_indices: list[int] = []
        # The track that originally owned an ID claims it before any alias does.
        ordered_indices = sorted(
            motorcycle_indices,
            key=lambda i: self.motorcycle_track_aliases.get(int(tracker_ids[i]))
            != int(tracker_ids[i]),
        )
        for index in ordered_indices:
            raw_id = int(tracker_ids[index])
            stable_id = self.motorcycle_track_aliases.get(raw_id)
            if stable_id is None or stable_id in used_stable_ids:
                new_indices.append(index)
            else:
                stable_ids[index] = stable_id
                used_stable_ids.add(stable_id)

        possible_matches: list[tuple[float, int, int]] = []
        for index in new_indices:
            for stable_id, state in self.motorcycle_track_states.items():
                frame_gap = self.frame_number - state.last_seen_frame
                if (
                    stable_id in used_stable_ids
                    or not 1 <= frame_gap <= MAX_MOTORCYCLE_ID_REASSOCIATION_GAP
                ):
                    continue
                cost = self._motorcycle_track_match_cost(
                    state, boxes[index], self.frame_number
                )
                if cost is not None:
                    possible_matches.append((cost, index, stable_id))

        assigned_indices: set[int] = set()
        for _, index, stable_id in sorted(possible_matches):
            if index in assigned_indices or stable_id in used_stable_ids:
                continue
            raw_id = int(tracker_ids[index])
            self.motorcycle_track_aliases[raw_id] = stable_id
            stable_ids[index] = stable_id
            assigned_indices.add(index)
            used_stable_ids.add(stable_id)

        for index in new_indices:
            if index not in assigned_indices:
                raw_id = int(tracker_ids[index])
                self.motorcycle_track_aliases[raw_id] = raw_id
                stable_ids[index] = raw_id

        for index in motorcycle_indices:
            stable_id = int(stable_ids[index])
            state = self.motorcycle_track_states.get(stable_id)
            previous_box = state.last_box.copy() if state is not None else None
            previous_seen_frame = (
                state.last_seen_frame if state is not None else None
            )
            self.motorcycle_track_states[stable_id] = _MotorcycleTrackState(
                last_seen_frame=self.frame_number,
                last_box=boxes[index].copy(),
                previous_seen_frame=previous_seen_frame,
                previous_box=previous_box,
            )

        for stable_id, state in list(self.motorcycle_track_states.items()):
            if (
                self.frame_number - state.last_seen_frame
                > MAX_MOTORCYCLE_ID_REASSOCIATION_GAP
            ):
                self.motorcycle_track_states.pop(stable_id, None)
        return stable_ids

    @staticmethod
    def _motorcycle_track_match_cost(
        state: _MotorcycleTrackState,
        candidate_box: np.ndarray,
        frame_number: int,
    ) -> float | None:
        frame_gap = frame_number - state.last_seen_frame
        last_box = state.last_box.astype(float, copy=True)
        last_center = (last_box[:2] + last_box[2:]) / 2.0
        predicted_center = last_center.copy()
        if (
            state.previous_box is not None
            and state.previous_seen_frame is not None
            and state.previous_seen_frame < state.last_seen_frame
        ):
            previous_box = state.previous_box.astype(float, copy=False)
            previous_center = (previous_box[:2] + previous_box[2:]) / 2.0
            frames_between = state.last_seen_frame - state.previous_seen_frame
            velocity = (last_center - previous_center) / frames_between
            box_scale = max(
                1.0,
                float(np.sqrt(max(
                    (last_box[2] - last_box[0]) * (last_box[3] - last_box[1]),
                    1.0,
                ))),
            )
            max_speed = box_scale * 0.5
            speed = float(np.linalg.norm(velocity))
            if speed > max_speed:
                velocity *= max_speed / speed
            predicted_center += velocity * frame_gap

        predicted_box = last_box.copy()
        predicted_box[[0, 2]] += predicted_center[0] - last_center[0]
        predicted_box[[1, 3]] += predicted_center[1] - last_center[1]
        candidate = candidate_box.astype(float, copy=False)
        intersection_left = max(predicted_box[0], candidate[0])
        intersection_top = max(predicted_box[1], candidate[1])
        intersection_right = min(predicted_box[2], candidate[2])
        intersection_bottom = min(predicted_box[3], candidate[3])
        intersection = max(0.0, intersection_right - intersection_left) * max(
            0.0, intersection_bottom - intersection_top
        )
        predicted_area = max(
            0.0, predicted_box[2] - predicted_box[0]
        ) * max(0.0, predicted_box[3] - predicted_box[1])
        candidate_area = max(0.0, candidate[2] - candidate[0]) * max(
            0.0, candidate[3] - candidate[1]
        )
        union = predicted_area + candidate_area - intersection
        overlap = intersection / union if union > 0 else 0.0
        candidate_center = (candidate[:2] + candidate[2:]) / 2.0
        distance = float(np.linalg.norm(candidate_center - predicted_center))
        normalizer = max(1.0, float(np.sqrt(max(predicted_area, 1.0))))
        normalized_distance = distance / normalizer
        if overlap < 0.35 and normalized_distance > 0.35:
            return None
        return normalized_distance + (1.0 - overlap) * 0.25

    @staticmethod
    def _person_boxes(
        result: Any,
        y_offset: int = 0,
        min_confidence: float = PERSON_CONF_THRESHOLD,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> list[np.ndarray]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        confidence = boxes.conf.detach().cpu().numpy()
        detections = [
            (box.copy(), float(box_confidence))
            for box, class_id, box_confidence in zip(
                boxes.xyxy.detach().cpu().numpy(), class_ids, confidence
            )
            if int(class_id) == 0 and float(box_confidence) >= min_confidence
        ]
        keep = _nms_indices(
            [box for box, _ in detections],
            [box_confidence for _, box_confidence in detections],
            iou_threshold=PERSON_NMS_IOU_THRESHOLD,
        )
        person_boxes = [detections[index][0] for index in keep]
        for box in person_boxes:
            box[[0, 2]] *= scale_x
            box[[1, 3]] = (box[[1, 3]] + y_offset) * scale_y
        return person_boxes

    def _detect_no_helmet(
        self,
        frame: np.ndarray,
        motorcycle_boxes: list[np.ndarray],
        motorcycle_track_ids: list[int] | None = None,
    ) -> list[np.ndarray]:
        self.last_head_boxes = []
        self.last_head_detections_by_motorcycle = {}
        if not self.enable_helmet_detection or self.helmet_model is None:
            return []
        if motorcycle_track_ids is None:
            motorcycle_track_ids = list(range(len(motorcycle_boxes)))
        if len(motorcycle_track_ids) != len(motorcycle_boxes):
            raise ValueError("Motorcycle boxes and tracker IDs must have equal lengths")
        motorcycle_rois: list[tuple[int, int, np.ndarray]] = []
        for motorcycle_box in motorcycle_boxes:
            bike_height = max(1.0, float(motorcycle_box[3] - motorcycle_box[1]))
            rider_zone = _expanded_rider_zone(motorcycle_box)
            crop_x1 = max(0, int(np.floor(rider_zone[0])))
            crop_y1 = max(0, int(np.floor(rider_zone[1])))
            crop_x2 = min(frame.shape[1], int(np.ceil(rider_zone[2])))
            crop_y2 = min(
                frame.shape[0],
                int(np.ceil(float(motorcycle_box[1]) + 0.5 * bike_height)),
            )
            if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                continue
            upper_body_roi = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            if upper_body_roi.size == 0:
                continue
            motorcycle_roi = cv2.resize(
                upper_body_roi,
                None,
                fx=HELMET_CROP_ZOOM,
                fy=HELMET_CROP_ZOOM,
                interpolation=cv2.INTER_CUBIC,
            )
            lab = cv2.cvtColor(motorcycle_roi, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(
                l_chan
            )
            motorcycle_roi = cv2.cvtColor(
                cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR
            )
            motorcycle_rois.append((crop_x1, crop_y1, motorcycle_roi))

        if not motorcycle_rois:
            return []
        roi_sources = (
            [roi for _, _, roi in motorcycle_rois]
            if len(motorcycle_rois) > 1
            else motorcycle_rois[0][2]
        )
        results = self.helmet_model.predict(
            roi_sources,
            conf=EFFECTIVE_HELMET_CONF,
            verbose=False,
            batch=min(len(motorcycle_rois), 4),
            imgsz=MODEL_IMGSZ,
        )
        if len(results) != len(motorcycle_rois):
            raise RuntimeError(
                "Helmet detector returned a different number of results "
                "than input motorcycle crops"
            )

        head_candidates: list[tuple[np.ndarray, int, float]] = []
        for (crop_x1, crop_y1, _), result in zip(motorcycle_rois, results):
            if result.boxes is None:
                continue
            names = getattr(result, "names", getattr(self.helmet_model, "names", {}))
            head_ids = _helmet_head_class_ids(names)
            boxes = result.boxes
            class_ids = boxes.cls.detach().cpu().numpy().astype(int)
            confidences = boxes.conf.detach().cpu().numpy()
            local_boxes = boxes.xyxy.detach().cpu().numpy()
            valid = [
                index
                for index, class_id in enumerate(class_ids)
                if int(class_id) in head_ids
                and float(confidences[index]) >= EFFECTIVE_HELMET_CONF
            ]
            local_head_boxes = [
                local_boxes[index].copy() / HELMET_CROP_ZOOM for index in valid
            ]
            local_confidences = [float(confidences[index]) for index in valid]
            for index in _nms_indices(local_head_boxes, local_confidences):
                box = local_head_boxes[index]
                class_id = int(class_ids[valid[index]])
                full_frame_box = box.copy()
                full_frame_box[[0, 2]] += crop_x1
                full_frame_box[[1, 3]] += crop_y1
                head_candidates.append(
                    (full_frame_box, class_id, local_confidences[index])
                )

        kept_heads = _nms_indices(
            [box for box, _, _ in head_candidates],
            [confidence for _, _, confidence in head_candidates],
            iou_threshold=0.65,
        )
        self.last_head_detections_by_motorcycle = {
            tracker_id: [] for tracker_id in motorcycle_track_ids
        }
        helmet_boxes: list[np.ndarray] = []
        for candidate_index in kept_heads:
            box, class_id, _ = head_candidates[candidate_index]
            motorcycle_index = _head_box_motorcycle_index(
                box, motorcycle_boxes
            )
            if motorcycle_index is None:
                continue
            tracker_id = motorcycle_track_ids[motorcycle_index]
            self.last_head_detections_by_motorcycle[tracker_id].append(
                (box, class_id)
            )
            self.last_head_boxes.append(box)
            if class_id == NO_HELMET_CLASS_ID:
                helmet_boxes.append(box)

        return helmet_boxes

    def _signal_state(
        self,
        frame: np.ndarray,
        result: Any,
        y_offset: int = 0,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> str:
        if self.signal_override == "Force RED":
            return "RED"
        if self.signal_override == "Force GREEN":
            return "GREEN"
        boxes = result.boxes
        if boxes is None:
            return "UNKNOWN"
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        indices = np.flatnonzero(class_ids == TRAFFIC_LIGHT_CLASS_ID)
        if len(indices) == 0:
            return "UNKNOWN"
        confidence = boxes.conf.detach().cpu().numpy()
        raw_box = (
            boxes.xyxy[int(indices[np.argmax(confidence[indices])])]
            .detach()
            .cpu()
            .numpy()
        )
        x1, y1, x2, y2 = (
            int(round(raw_box[0] * scale_x)),
            int(round((raw_box[1] + y_offset) * scale_y)),
            int(round(raw_box[2] * scale_x)),
            int(round((raw_box[3] + y_offset) * scale_y)),
        )
        height, width = frame.shape[:2]
        roi = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        if roi.size == 0:
            return "UNKNOWN"
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red_low = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([10, 255, 255]))
        red_high = cv2.inRange(hsv, np.array([170, 80, 80]), np.array([180, 255, 255]))
        green = cv2.inRange(hsv, np.array([35, 60, 60]), np.array([90, 255, 255]))
        red_pixels = int(cv2.countNonZero(red_low) + cv2.countNonZero(red_high))
        green_pixels = int(cv2.countNonZero(green))
        if max(red_pixels, green_pixels) < 3:
            return "UNKNOWN"
        return "RED" if red_pixels >= green_pixels else "GREEN"

    def _record_violation(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        tracker_id: int,
        violation_type: str,
        vehicle_type: str,
        box: np.ndarray,
        buffered_vehicle_frames: list[
            tuple[float, np.ndarray, float | None, float]
        ],
    ) -> dict[str, Any] | None:
        now = datetime.now().astimezone()
        timestamp = now.strftime("%Y%m%d_%H%M%S_%f")
        stem = f"{timestamp}_tracker{tracker_id}_{violation_type.lower().replace(' ', '_')}"
        x1, y1, x2, y2 = (int(value) for value in box)
        height, width = frame.shape[:2]
        crop_x1 = int(np.clip(x1, 0, width - 1))
        crop_y1 = int(np.clip(y1, 0, height - 1))
        crop_x2 = int(np.clip(x2, crop_x1 + 1, width))
        crop_y2 = int(np.clip(y2, crop_y1 + 1, height))
        plate_text, ocr_confidence = "", 0.0
        plate_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        vehicle_crops = [entry[1] for entry in buffered_vehicle_frames]
        vertical_motions = [entry[2] for entry in buffered_vehicle_frames]
        vehicle_aspect_ratios = [entry[3] for entry in buffered_vehicle_frames]
        if not vehicle_crops:
            vehicle_crops = [plate_crop]
            vertical_motions = [None]
            vehicle_aspect_ratios = [
                max(1, crop_x2 - crop_x1) / max(1, crop_y2 - crop_y1)
            ]
        plate_reads = []
        try:
            plate_reads.append(
                self.plate_reader.read_candidates(
                    vehicle_crops,
                    vertical_motions=vertical_motions,
                    vehicle_aspect_ratios=vehicle_aspect_ratios,
                    vehicle_classes=[vehicle_type] * len(vehicle_crops),
                )
            )
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
            LOGGER.exception("ANPR failed for tracker %s: %s", tracker_id, error)
        if plate_reads:
            plate_read = max(
                plate_reads, key=lambda item: (item.valid, item.confidence)
            )
            valid_plate = _clean_indian_plate(plate_read.text)
            if valid_plate:
                plate_text = valid_plate
                ocr_confidence = plate_read.confidence
                plate_crop = plate_read.crop
        if not self.can_log_violation(tracker_id, violation_type):
            return None
        if self.database.has_recent_violation(
            tracker_id=tracker_id,
            violation_type=violation_type,
            plate_number=plate_text,
            timestamp=now,
            session_id=self.video_session_id,
            cooldown_seconds=COOLDOWN_SECONDS,
        ):
            return None

        frame_path = self.evidence_dir / f"{stem}_frame.jpg"
        plate_path = self.evidence_dir / f"{stem}_plate.jpg"
        jpeg_parameters = [cv2.IMWRITE_JPEG_QUALITY, 98]
        if not cv2.imwrite(str(frame_path), annotated, jpeg_parameters):
            raise OSError(f"Could not write evidence frame: {frame_path}")
        if not cv2.imwrite(str(plate_path), plate_crop, jpeg_parameters):
            frame_path.unlink(missing_ok=True)
            raise OSError(f"Could not write plate evidence: {plate_path}")

        record_id = self.database.add_violation(
            tracker_id=tracker_id,
            violation_type=violation_type,
            vehicle_type=vehicle_type,
            plate_number=plate_text,
            ocr_confidence=ocr_confidence,
            frame_image_path=frame_path,
            plate_image_path=plate_path,
            timestamp=now,
            session_id=self.video_session_id,
            cooldown_seconds=COOLDOWN_SECONDS,
        )
        if record_id is None:
            frame_path.unlink(missing_ok=True)
            plate_path.unlink(missing_ok=True)
            return None
        return {
            "id": record_id,
            "tracker_id": tracker_id,
            "violation_type": violation_type,
            "plate_number": plate_text,
            "ocr_confidence": ocr_confidence,
        }

    def _refresh_plate_record(self, tracker_id: int) -> None:
        """Retry OCR for a recorded track and retain only better valid plate reads."""
        record_ids = [
            record_id
            for (record_tracker_id, _), record_id
            in self.logged_track_violations.items()
            if record_tracker_id == tracker_id
        ]
        if not record_ids:
            return
        last_refresh = self.plate_refresh_last_frame.get(tracker_id, -15)
        if self.frame_number - last_refresh < 15:
            return
        self.plate_refresh_last_frame[tracker_id] = self.frame_number
        buffered_frames = self.plate_frame_buffers.get(tracker_id, [])
        if not buffered_frames:
            return
        try:
            plate_read = self.plate_reader.read_candidates(
                [entry[1] for entry in buffered_frames],
                vertical_motions=[entry[2] for entry in buffered_frames],
                vehicle_aspect_ratios=[entry[3] for entry in buffered_frames],
                vehicle_classes=[
                    self.tracker_vehicle_type.get(tracker_id, "vehicle")
                ] * len(buffered_frames),
            )
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
            LOGGER.exception(
                "Could not refresh plate OCR for tracker %s: %s", tracker_id, error
            )
            return

        valid_plate = _clean_indian_plate(plate_read.text)
        if not valid_plate or plate_read.crop.size == 0:
            return
        evidence_path = self.evidence_dir / (
            f"{self.video_session_id}_tracker{tracker_id}_"
            f"frame{self.frame_number}_plate.jpg"
        )
        if not cv2.imwrite(
            str(evidence_path),
            plate_read.crop,
            [cv2.IMWRITE_JPEG_QUALITY, 98],
        ):
            raise OSError(f"Could not write updated plate evidence: {evidence_path}")
        updated = False
        try:
            for record_id in record_ids:
                updated = self.database.update_violation_plate(
                    violation_id=record_id,
                    plate_number=valid_plate,
                    ocr_confidence=plate_read.confidence,
                    plate_image_path=evidence_path,
                ) or updated
        finally:
            if not updated:
                evidence_path.unlink(missing_ok=True)