"""Central configuration for the traffic violation detection application."""

from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
EVIDENCE_DIR = PROJECT_DIR / "evidence"
DATABASE_PATH = PROJECT_DIR / "violations.db"

DEFAULT_MODEL = "yolov8n.pt"
TRACKER_CONFIG_PATH = PROJECT_DIR / "custom_botsort.yaml"
MODEL_IMGSZ = 416
PLATE_MODEL_IMGSZ = 640
PLATE_CONF_THRESHOLD = 0.20
HELMET_CONF_THRESHOLD = 0.28
COOLDOWN_SECONDS = 300
# The Colab-trained custom weights run directly in PyTorch; only YOLOv8n uses OpenVINO.
USE_OPENVINO_FOR_CUSTOM_MODELS = False
HELMET_MODEL_PATH = PROJECT_DIR / "helmet_model.pt"
PLATE_MODEL_PATH = PROJECT_DIR / "plate_model.pt"
HELMET_CLASS_ID = 0
NO_HELMET_CLASS_ID = 1
PLATE_CLASS_ID = 0

# COCO class IDs used by the default YOLOv8 model.
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
TRAFFIC_LIGHT_CLASS_ID = 9

DEFAULT_CONFIDENCE = 0.25
STOP_LINE_Y = 0.72
DEFAULT_STOP_LINE_Y = STOP_LINE_Y
ROI_TOP_CROP = 0.25
MOTION_THRESHOLD = 1.0
MOTION_INFERENCE_INTERVAL = 15
WRONG_WAY_CENTER_WINDOW = 8
WRONG_WAY_VOTE_WINDOW = 5
WRONG_WAY_REQUIRED_VOTES = 3
WRONG_WAY_MIN_DISPLACEMENT = 8.0
TRACKER_ACTIVATION_THRESHOLD = 0.25
TRACKER_MATCH_THRESHOLD = 0.8
TRACKER_LOST_BUFFER = 120

VIOLATION_HELMETLESS = "Rider Without Helmet"
VIOLATION_PILLION_HELMETLESS = "Pillion Without Helmet"
VIOLATION_RED_LIGHT = "Red-Light Jumping"
VIOLATION_TRIPLE_RIDING = "Triple-Seat Riding"
VIOLATION_WRONG_WAY = "Wrong-Way Riding"
VIOLATION_TYPES = (
    VIOLATION_HELMETLESS,
    VIOLATION_PILLION_HELMETLESS,
    VIOLATION_TRIPLE_RIDING,
    VIOLATION_WRONG_WAY,
    VIOLATION_RED_LIGHT,
)

EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
