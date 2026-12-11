"""Environment-backed settings for the practice API."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT / "backend"
load_dotenv(BACKEND_DIR / ".env")


def path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default.resolve()
    candidate = Path(value).expanduser()
    return (BACKEND_DIR / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()


GRU_MODEL_PATH = path_from_env(
    "VSL_GRU_MODEL_PATH",
    path_from_env("VSL_MODEL_PATH", ROOT / "models" / "gru_best.pt"),
)
LSTM_MODEL_PATH = path_from_env("VSL_LSTM_MODEL_PATH", ROOT / "models" / "lstm_best.pt")
# Backward-compatible alias for the existing GRU-only setup.
MODEL_PATH = GRU_MODEL_PATH
MAX_UPLOAD_BYTES = int(os.getenv("VSL_MAX_UPLOAD_MB", "50")) * 1024 * 1024
TOP_K = max(1, int(os.getenv("VSL_TOP_K", "5")))
