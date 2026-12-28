import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from anpr import PlateReader, normalize_indian_plate, preprocess_plate
from config import PLATE_CONF_THRESHOLD, PLATE_MODEL_IMGSZ


class FakeOCRReader:
    def __init__(self, text: str, confidence: float) -> None:
        self.text = text
        self.confidence = confidence
        self.calls = 0

    def __call__(self, image: np.ndarray) -> list[tuple[str, float]]:
        self.calls += 1
        return [(self.text, self.confidence)]


class TrackingOCRReader:
    def __init__(self) -> None:
        self.crop_values: list[int] = []

    def __call__(self, image: np.ndarray) -> list[tuple[str, float]]:
        self.crop_values.append(int(image[0, 0, 0]))
        return [("UP 16 AB", 0.9)]


class PlateReaderTests(unittest.TestCase):
    def test_partial_plate_with_confidence_is_retained(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        ocr = FakeOCRReader("UP 16 AB", 0.76)
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        with patch.object(reader, "_read_plate", side_effect=ocr):
            result = reader.read(frame, (0, 0, 160, 80))

        self.assertEqual(result.text, "UP16AB")
        self.assertEqual(result.confidence, 0.76)
        self.assertFalse(result.valid)
        self.assertEqual(ocr.calls, 1)

    def test_partial_plate_below_confidence_threshold_is_rejected(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        ocr = FakeOCRReader("UP 16 AB", 0.25)
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        with patch.object(reader, "_read_plate", side_effect=ocr):
            result = reader.read(frame, (0, 0, 160, 80))

        self.assertEqual(result.text, "")
        self.assertEqual(result.confidence, 0.0)

    def test_plate_preprocessing_upscales_by_two_point_five(self) -> None:
        crop = np.zeros((10, 20, 3), dtype=np.uint8)

        processed = preprocess_plate(crop)

        self.assertEqual(processed.shape, (25, 50))

    def test_plate_normalization_accepts_partial_text(self) -> None:
        self.assertEqual(normalize_indian_plate("KA 05 AB"), ("KA05AB", False))

    def test_multi_frame_ocr_uses_three_sharpest_plate_crops(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        ocr = TrackingOCRReader()
        vehicle_crops = [
            np.full((8, 8, 3), value, dtype=np.uint8)
            for value in (1, 2, 3, 4, 5)
        ]
        with (
            patch.object(
                reader,
                "locate_plates",
                side_effect=lambda crop, box, **kwargs: [crop],
            ),
            patch(
                "anpr.cv2.Laplacian",
                side_effect=lambda image, depth: np.array(
                    [
                        [
                            float(image[0, 0]),
                            -float(image[0, 0]),
                        ]
                    ],
                    dtype=np.float64,
                ),
            ),
            patch("anpr.preprocess_plate", side_effect=lambda crop: crop),
            patch.object(reader, "_read_plate", side_effect=ocr),
        ):
            result = reader.read_candidates(vehicle_crops)

        self.assertEqual(ocr.crop_values, [5, 4, 3])
        self.assertEqual(result.text, "UP16AB")
        self.assertEqual(result.confidence, 0.9)

    def test_approaching_fallback_uses_upper_front_apron(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        vehicle = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)

        crops = reader._fallback_plate_crops(
            vehicle,
            vertical_motion=2.0,
            vehicle_aspect_ratio=0.8,
            vehicle_class="car",
        )

        self.assertEqual(len(crops), 1)
        self.assertTrue(np.array_equal(crops[0], vehicle[20:65]))

    def test_receding_fallback_uses_lower_rear_region(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        vehicle = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)

        crops = reader._fallback_plate_crops(
            vehicle, vertical_motion=-1.0, vehicle_aspect_ratio=0.5
        )

        self.assertEqual(len(crops), 1)
        self.assertTrue(np.array_equal(crops[0], vehicle[50:]))

    def test_single_frame_front_geometry_selects_apron(self) -> None:
        vehicle = np.zeros((120, 70, 3), dtype=np.uint8)

        crops = PlateReader._fallback_plate_crops(
            vehicle, vehicle_aspect_ratio=0.58
        )

        self.assertEqual(crops[0].shape, (54, 70, 3))

    def test_plate_detector_receives_full_vehicle_crop_and_configured_threshold(self) -> None:
        reader = PlateReader(plate_model_path="mock-plate-model.pt")

        class EmptyBoxes:
            cls = np.empty((0,), dtype=np.float32)
            conf = np.empty((0,), dtype=np.float32)
            xyxy = np.empty((0, 4), dtype=np.float32)

            def __len__(self) -> int:
                return 0

        model = SimpleNamespace(
            predict=Mock(
                return_value=[SimpleNamespace(boxes=EmptyBoxes())]
            )
        )
        reader._plate_class_ids = {0}
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(reader, "_load_plate_model", return_value=model):
            crops = reader.locate_plates(
                frame, (400, 300, 1200, 900), vertical_motion=1.0
            )

        model.predict.assert_called_once()
        args, kwargs = model.predict.call_args
        self.assertEqual(args[0].shape, (600, 800, 3))
        self.assertEqual(kwargs["conf"], PLATE_CONF_THRESHOLD)
        self.assertEqual(kwargs["imgsz"], PLATE_MODEL_IMGSZ)
        self.assertEqual(crops[0].shape, (270, 800, 3))

    def test_tesseract_combines_multiline_plate_and_confidence(self) -> None:
        reader = PlateReader(plate_model_path="missing-plate-model.pt")
        reader._tesseract_path = "tesseract"
        tsv = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\t"
            "top\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t0\t0\t60\t20\t82\tUP15D\n"
            "5\t1\t1\t1\t2\t1\t0\t20\t60\t20\t80\tJ1493\n"
        )
        completed = SimpleNamespace(
            returncode=0, stdout=tsv.encode("utf-8"), stderr=b""
        )
        crop = np.zeros((20, 40, 3), dtype=np.uint8)
        with patch("anpr.subprocess.run", return_value=completed):
            readings = reader._read_text(crop)

        self.assertIn(("UP15DJ1493", 0.81), readings)


if __name__ == "__main__":
    unittest.main()


def test_merge_plate_halves_builds_a_ten_character_plate() -> None:
    from anpr import merge_plate_halves

    # (left-part read, right-part read) -> plate, taken from real video crops.
    cases = [
        (("UP14HF", "HF9686"), "UP14HF9686"),
        (("UP14D", "KDX8554"), "UP14DX8554"),
        (("UP14F", "4FA9456"), "UP14FA9456"),
        (("HR29B", "BBG7381"), "HR29BG7381"),
        (("UP25G", "5GT4992"), "UP25GT4992"),
        (("UP15D", "D1493"), "UP15D1493"),  # one-letter series
    ]
    for (left, right), expected in cases:
        assert merge_plate_halves(left, right) == expected


def test_merge_plate_halves_returns_the_longer_read_when_unusable() -> None:
    from anpr import merge_plate_halves

    assert merge_plate_halves("UP14", "12") == "UP14"
