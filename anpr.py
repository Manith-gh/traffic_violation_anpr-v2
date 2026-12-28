"""License plate localization, image enhancement, OCR, and Indian plate cleanup."""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

if __package__:
    from .config import (
        PLATE_CLASS_ID,
        PLATE_CONF_THRESHOLD,
        PLATE_MODEL_IMGSZ,
        PLATE_MODEL_PATH,
        USE_OPENVINO_FOR_CUSTOM_MODELS,
    )
else:
    from config import (
        PLATE_CLASS_ID,
        PLATE_CONF_THRESHOLD,
        PLATE_MODEL_IMGSZ,
        PLATE_MODEL_PATH,
        USE_OPENVINO_FOR_CUSTOM_MODELS,
    )

LOGGER = logging.getLogger(__name__)
INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$")
OCR_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
TWO_LINE_MAX_ASPECT = 1.9  # width / height below this is a two-line plate
_TO_DIGIT = str.maketrans("OQDILZSBG", "001112586")
_TO_LETTER = str.maketrans("0123568", "OIZESGB")


def merge_plate_halves(left: str, right: str) -> str:
    """Merge OCR reads of the left and right part of a one-line Indian plate.

    The left part gives the state code and district (first four characters);
    the right part gives the last four digits and the series letters. The two
    parts overlap in the middle, so the series letters are taken from where
    they agree.
    """
    if len(left) < 4 or len(right) < 5:
        return left if len(left) > len(right) else right
    state = left[:2].translate(_TO_LETTER)
    district = left[2:4].translate(_TO_DIGIT)
    digits = right[-4:].translate(_TO_DIGIT)
    right_letters = re.search(r"[A-Z]*$", right[:-4]).group()[-2:]
    left_letters = re.match(r"[A-Z]*", left[4:]).group()[:2]
    series = right_letters
    if len(series) < 2 and left_letters:
        if len(left_letters) >= 2:
            series = left_letters
        elif series != left_letters:
            series = left_letters + series
    return state + district + series + digits


@dataclass(frozen=True)
class PlateRead:
    """OCR result with its best available crop and validation confidence."""

    text: str
    confidence: float
    crop: np.ndarray
    valid: bool


def _normalize_plate(raw_text: str) -> tuple[str, bool]:
    """Correct OCR confusion using the expected Indian registration layout."""
    compact = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if len(compact) < 6:
        return compact, False
    if len(compact) < 9:
        return compact, False

    compact = compact[:10]
    corrected = list(compact)
    # State code, district code, one/two series letters, then four digits.
    for index in range(min(2, len(corrected))):
        corrected[index] = {"0": "O", "8": "B", "1": "I"}.get(
            corrected[index], corrected[index]
        )
    for index in range(2, min(4, len(corrected))):
        corrected[index] = {"O": "0", "I": "1", "B": "8"}.get(
            corrected[index], corrected[index]
        )

    # Standard plates are 10 characters; allow a single series letter by
    # applying the 4-digit suffix from the right edge.
    suffix_start = len(corrected) - 4
    for index in range(max(4, suffix_start), len(corrected)):
        corrected[index] = {"O": "0", "I": "1", "B": "8"}.get(
            corrected[index], corrected[index]
        )
    for index in range(4, max(4, suffix_start)):
        corrected[index] = {"0": "O", "8": "B", "1": "I"}.get(
            corrected[index], corrected[index]
        )

    result = "".join(corrected)
    return result, bool(INDIAN_PLATE_PATTERN.fullmatch(result))


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    """Upscale, denoise, and enhance local contrast for OCR."""
    if crop.size == 0:
        raise ValueError("Cannot preprocess an empty plate crop")
    enlarged = cv2.resize(
        crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC
    )
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    softened = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.5, softened, -0.5, 0)


class PlateReader:
    """Read Indian vehicle registration plates using an optional YOLO model."""

    def __init__(self, plate_model_path: Path | str = PLATE_MODEL_PATH) -> None:
        self.plate_model_path = Path(plate_model_path)
        self._plate_model: Any | None = None
        self._plate_class_ids: set[int] = set()
        self._tesseract_path: str | None = None
        self._plate_ocr: Any | None = None

    def _load_plate_model(self) -> Any | None:
        if self._plate_model is not None:
            return self._plate_model
        if not self.plate_model_path.is_file():
            LOGGER.info(
                "Plate model not found at %s; using vehicle ROI heuristic",
                self.plate_model_path,
            )
            return None
        try:
            from ultralytics import YOLO
            import torch

            openvino_path = self.plate_model_path.with_name(
                f"{self.plate_model_path.stem}_openvino_model"
            )
            if (
                USE_OPENVINO_FOR_CUSTOM_MODELS
                and not torch.cuda.is_available()
                and openvino_path.is_dir()
            ):
                try:
                    model = YOLO(str(openvino_path), task="detect")
                    model.overrides["batch"] = 1
                except Exception:
                    LOGGER.exception(
                        "Could not load OpenVINO plate model; using PyTorch weights"
                    )
                    model = YOLO(str(self.plate_model_path))
            else:
                model = YOLO(str(self.plate_model_path))
            names = model.names
            if isinstance(names, dict):
                name_items = names.items()
            else:
                name_items = enumerate(names)
            class_names = {
                int(class_id): str(name).strip().lower().replace("-", "_").replace(" ", "_")
                for class_id, name in name_items
            }
            if class_names.get(PLATE_CLASS_ID) != "license_plate":
                LOGGER.error(
                    "Plate model at %s must have license_plate at class ID %s; "
                    "names=%s",
                    self.plate_model_path,
                    PLATE_CLASS_ID,
                    names,
                )
                return None
            self._plate_class_ids = {PLATE_CLASS_ID}
            LOGGER.info(
                "Loaded plate model from %s with class IDs %s; names=%s",
                self.plate_model_path,
                sorted(self._plate_class_ids),
                names,
            )
            self._plate_model = model
        except (ImportError, OSError, RuntimeError) as error:
            LOGGER.exception("Unable to load plate detector: %s", error)
            return None
        return self._plate_model

    def _load_ocr(self) -> str:
        if self._tesseract_path is not None:
            return self._tesseract_path
        candidates = [shutil.which("tesseract")]
        if os.name == "nt":
            candidates.extend(
                [
                    str(Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                        / "Tesseract-OCR" / "tesseract.exe"),
                    str(Path(os.environ.get("LOCALAPPDATA", ""))
                        / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
                ]
            )
        self._tesseract_path = next(
            (
                candidate
                for candidate in candidates
                if candidate and Path(candidate).is_file()
            ),
            None,
        )
        if self._tesseract_path is None:
            raise RuntimeError(
                "Tesseract OCR was not found. Install it and ensure "
                "tesseract.exe is available on PATH."
            )
        return self._tesseract_path

    def _read_text(self, crop: np.ndarray) -> list[tuple[str, float]]:
        executable = self._load_ocr()
        processed = preprocess_plate(crop)
        encoded_ok, encoded = cv2.imencode(".png", processed)
        if not encoded_ok:
            raise OSError("Could not encode the plate crop for OCR")
        try:
            result = subprocess.run(
                [
                    executable,
                    "stdin",
                    "stdout",
                    "-l",
                    "eng",
                    "--oem",
                    "1",
                    "--psm",
                    "6",
                    "tsv",
                    "-c",
                    f"tessedit_char_whitelist={OCR_ALPHABET}",
                ],
                input=encoded.tobytes(),
                capture_output=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Tesseract OCR timed out") from error
        if result.returncode != 0:
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract OCR failed: {details}")

        words_by_line: dict[tuple[int, int, int, int], list[tuple[str, float]]] = {}
        for row in csv.DictReader(
            io.StringIO(result.stdout.decode("utf-8", errors="replace")),
            delimiter="\t",
        ):
            text = (row.get("text") or "").strip()
            try:
                confidence = float(row.get("conf", "-1"))
                line_key = (
                    int(row["page_num"]),
                    int(row["block_num"]),
                    int(row["par_num"]),
                    int(row["line_num"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if text and confidence >= 0:
                words_by_line.setdefault(line_key, []).append(
                    (text, confidence / 100.0)
                )

        line_readings = [
            (
                "".join(text for text, _ in words),
                float(np.mean([confidence for _, confidence in words])),
            )
            for words in words_by_line.values()
        ]
        if len(line_readings) > 1:
            line_readings.append(
                (
                    "".join(text for text, _ in line_readings),
                    float(np.mean([confidence for _, confidence in line_readings])),
                )
            )
        return line_readings

    def _read_plate(self, crop: np.ndarray) -> list[tuple[str, float]]:
        """Read a plate with the plate-specific OCR model (Tesseract as fallback).

        The OCR model can output at most 9 characters, but a standard Indian
        plate has 10. So the plate is read in two parts and the parts are merged:
        top and bottom lines for two-line (motorcycle) plates, left and right
        halves for one-line plates.
        """
        if self._plate_ocr is None:
            try:
                from fast_plate_ocr import LicensePlateRecognizer

                self._plate_ocr = LicensePlateRecognizer("cct-s-v1-global-model")
            except Exception:
                LOGGER.exception("fast-plate-ocr unavailable; using Tesseract")
                self._plate_ocr = False
        if self._plate_ocr is False:
            return self._read_text(crop)

        height, width = crop.shape[:2]
        if height < 4 or width < 4:
            return []
        full_text, full_conf = self._ocr_part(crop)
        candidates: list[tuple[str, float]] = []

        mid = height // 2
        top_text, top_conf = self._ocr_part(crop[: mid + 1])
        bottom_text, bottom_conf = self._ocr_part(crop[mid:])
        two_line = (top_text + bottom_text, min(top_conf, bottom_conf))

        left_text, left_conf = self._ocr_part(crop[:, : int(width * 0.58)])
        right_text, right_conf = self._ocr_part(crop[:, int(width * 0.42) :])
        one_line = (
            merge_plate_halves(left_text, right_text),
            min(left_conf, right_conf),
        )

        # Try the layout the crop shape suggests first, but accept either.
        if width / height < TWO_LINE_MAX_ASPECT:
            candidates = [two_line, one_line]
        else:
            candidates = [one_line, two_line]
        valid = [c for c in candidates if INDIAN_PLATE_PATTERN.match(c[0])]
        if valid:
            return [max(valid, key=lambda c: c[1])]
        merged, merged_conf = candidates[0]

        if INDIAN_PLATE_PATTERN.match(full_text):
            return [(full_text, full_conf)]
        best = merged if len(merged) >= len(full_text) else full_text
        best_conf = merged_conf if best == merged else full_conf
        return [(best, best_conf)] if best else []

    def _ocr_part(self, image: np.ndarray) -> tuple[str, float]:
        """Run the OCR model on one image; returns (text, mean confidence)."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        texts, probabilities = self._plate_ocr.run(rgb, return_confidence=True)
        raw = texts[0]
        confidences = [
            float(p) for char, p in zip(raw, probabilities[0]) if char != "_"
        ]
        text = raw.replace("_", "")
        return (text, float(np.mean(confidences))) if text else ("", 0.0)

    def locate_plates(
        self,
        frame: np.ndarray,
        vehicle_box: tuple[int, int, int, int],
        *,
        vertical_motion: float | None = None,
        vehicle_aspect_ratio: float | None = None,
        vehicle_class: str = "vehicle",
    ) -> list[np.ndarray]:
        """Find plate crops, preferring detector boxes over directional fallbacks."""
        x1, y1, x2, y2 = vehicle_box
        height, width = frame.shape[:2]
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, x1 + 1, width))
        y2 = int(np.clip(y2, y1 + 1, height))
        vehicle = frame[y1:y2, x1:x2].copy()
        if vehicle.size == 0:
            raise ValueError("Vehicle bounding box produced an empty image crop")

        model = self._load_plate_model()
        if model is not None:
            result = model.predict(
                vehicle,
                conf=PLATE_CONF_THRESHOLD,
                verbose=False,
                batch=1,
                imgsz=PLATE_MODEL_IMGSZ,
                classes=sorted(self._plate_class_ids),
            )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                class_ids = boxes.cls.detach().cpu().numpy().astype(int)
                confidences = boxes.conf.detach().cpu().numpy()
                plate_indices = np.flatnonzero(
                    np.isin(class_ids, list(self._plate_class_ids))
                )
                if len(plate_indices) == 0:
                    return self._fallback_plate_crops(
                        vehicle, vertical_motion, vehicle_aspect_ratio, vehicle_class
                    )
                best_index = int(
                    plate_indices[np.argmax(confidences[plate_indices])]
                )
                px1, py1, px2, py2 = (
                    int(value) for value in boxes.xyxy[best_index].detach().cpu().numpy()
                )
                plate = vehicle[
                    max(0, py1):min(vehicle.shape[0], py2),
                    max(0, px1):min(vehicle.shape[1], px2),
                ]
                if plate.size:
                    return [plate.copy()]

        return self._fallback_plate_crops(
            vehicle, vertical_motion, vehicle_aspect_ratio, vehicle_class
        )

    @staticmethod
    def _fallback_plate_crops(
        vehicle: np.ndarray,
        vertical_motion: float | None = None,
        vehicle_aspect_ratio: float | None = None,
        vehicle_class: str = "vehicle",
    ) -> list[np.ndarray]:
        """Choose the front region for approaching vehicles, rear for receding ones."""
        vehicle_height, vehicle_width = vehicle.shape[:2]

        if vertical_motion is not None:
            moving_toward_camera = vertical_motion > 0
        elif vehicle_aspect_ratio is not None:
            moving_toward_camera = vehicle_aspect_ratio < 0.75
        else:
            moving_toward_camera = False

        # Approaching vehicles expose their front plate; receding vehicles
        # expose their rear plate.
        if moving_toward_camera:
            y1 = int(vehicle_height * 0.20)
            y2 = max(y1 + 1, int(vehicle_height * 0.65))
        else:
            y1 = int(vehicle_height * 0.50)
            y2 = vehicle_height
        return [vehicle[y1:y2, :].copy()]

    def locate_plate(
        self, frame: np.ndarray, vehicle_box: tuple[int, int, int, int],
        *, vehicle_class: str = "vehicle",
    ) -> np.ndarray:
        """Return the first detected or fallback plate crop."""
        return self.locate_plates(frame, vehicle_box, vehicle_class=vehicle_class)[0]

    def read(
        self, frame: np.ndarray, vehicle_box: tuple[int, int, int, int],
        *, vehicle_class: str = "vehicle",
    ) -> PlateRead:
        """Locate and OCR a plate in a vehicle crop."""
        x1, y1, x2, y2 = vehicle_box
        height, width = frame.shape[:2]
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, x1 + 1, width))
        y2 = int(np.clip(y2, y1 + 1, height))
        vehicle = frame[y1:y2, x1:x2].copy()
        if vehicle.size == 0:
            raise ValueError("Vehicle bounding box produced an empty image crop")
        aspect_ratio = max(1, x2 - x1) / max(1, y2 - y1)
        return self.read_candidates(
            [vehicle], vehicle_aspect_ratios=[aspect_ratio],
            vehicle_classes=[vehicle_class],
        )

    def read_candidates(
        self,
        vehicle_crops: Sequence[np.ndarray],
        *,
        vertical_motions: Sequence[float | None] | None = None,
        vehicle_aspect_ratios: Sequence[float | None] | None = None,
        vehicle_classes: Sequence[str] | None = None,
    ) -> PlateRead:
        """Rank plate crops from buffered vehicle frames and OCR the sharpest three."""
        plate_crops: list[tuple[float, np.ndarray]] = []
        fallback_crop: np.ndarray | None = None
        for index, vehicle in enumerate(vehicle_crops):
            if vehicle.size == 0:
                continue
            fallback_crop = vehicle
            height, width = vehicle.shape[:2]
            vertical_motion = (
                vertical_motions[index]
                if vertical_motions is not None and index < len(vertical_motions)
                else None
            )
            aspect_ratio = (
                vehicle_aspect_ratios[index]
                if vehicle_aspect_ratios is not None
                and index < len(vehicle_aspect_ratios)
                else None
            )
            v_class = (
                vehicle_classes[index]
                if vehicle_classes is not None and index < len(vehicle_classes)
                else "vehicle"
            )
            for crop in self.locate_plates(
                vehicle,
                (0, 0, width, height),
                vertical_motion=vertical_motion,
                vehicle_aspect_ratio=aspect_ratio,
                vehicle_class=v_class,
            ):
                if crop.size == 0:
                    continue
                gray = (
                    crop
                    if crop.ndim == 2
                    else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                )
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                plate_crops.append((sharpness, crop))
        if not plate_crops:
            if fallback_crop is None:
                raise ValueError("No non-empty vehicle crops were provided for OCR")
            return PlateRead("", 0.0, fallback_crop.copy(), False)

        plate_crops.sort(key=lambda item: item[0], reverse=True)
        sharpest_crops = [crop for _, crop in plate_crops[:3]]
        readings: list[PlateRead] = []
        for crop in sharpest_crops:
            for candidate, raw_confidence in self._read_plate(crop):
                cleaned, valid = _normalize_plate(candidate)
                confidence = float(np.clip(float(raw_confidence), 0.0, 1.0))
                if not valid and (len(cleaned) < 6 or confidence <= 0.25):
                    continue
                readings.append(PlateRead(cleaned, confidence, crop, valid))
        if not readings:
            return PlateRead("", 0.0, sharpest_crops[0], False)
        return max(readings, key=lambda item: (item.valid, item.confidence))


def normalize_indian_plate(raw_text: str) -> tuple[str, bool]:
    """Public testable interface for Indian RTO-format correction."""
    return _normalize_plate(raw_text)
