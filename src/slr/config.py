"""Cấu hình chung cho toàn dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
DATA_RAW = ROOT / "data" / "raw"

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

# Kích thước vector đặc trưng mỗi frame
N_POSE = 33 * 3        # x, y, z
N_HAND = 21 * 3        # x, y, z (mỗi tay)
N_BLEND = 52           # face blendshapes
FEATURE_DIM = N_POSE + 2 * N_HAND + N_BLEND  # = 277
