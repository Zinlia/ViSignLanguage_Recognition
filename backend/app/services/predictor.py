"""Inference adapter for the project's saved PyTorch sequence checkpoints."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from slr.landmark_extractor import LandmarkExtractor
from slr.models import build_model
from slr.preprocess.landmarks import (
    PreprocessConfig, detection_rates, preprocess_sequence, presence, split_raw,
)


class VSLPredictor:
    def __init__(self, checkpoint_path: Path, expected_model: str | None = None):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.name = str(checkpoint.get("model", "")).lower()
        if self.name not in {"gru", "lstm"}:
            raise ValueError(f"Unsupported checkpoint model: {self.name!r}")
        if expected_model is not None and self.name != expected_model:
            raise ValueError(f"Expected a {expected_model.upper()} checkpoint; got {self.name!r}")
        required = {"state_dict", "in_dim", "n_classes", "hidden", "dropout", "mean", "std", "labels"}
        missing = required.difference(checkpoint)
        if missing:
            raise ValueError(f"Checkpoint is missing inference fields: {sorted(missing)}")

        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint = checkpoint
        self.labels = list(checkpoint["labels"])
        self.in_dim = int(checkpoint["in_dim"])
        self.seq_len = int(checkpoint.get("seq_len") or self._dataset_seq_len())
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)
        if len(self.labels) != int(checkpoint["n_classes"]):
            raise ValueError("Checkpoint class count does not match labels.")
        if self.mean.shape != (self.in_dim,) or self.std.shape != (self.in_dim,):
            raise ValueError("Checkpoint normalization dimensions do not match in_dim.")
        if self.in_dim != 328:
            raise ValueError(f"Checkpoint feature dimension {self.in_dim} is not the project's expected 328.")

        self.model = build_model(
            self.name, self.in_dim, len(self.labels), hidden=int(checkpoint["hidden"]),
            layers=int(checkpoint.get("layers", 2)), dropout=float(checkpoint["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.preprocess_config = PreprocessConfig(seq_len=self.seq_len)

    @staticmethod
    def _dataset_seq_len() -> int:
        report = ROOT / "data" / "processed" / "build_report.json"
        if report.is_file():
            import json
            return int(json.loads(report.read_text(encoding="utf-8"))["seq_len"])
        return 30

    def metadata(self) -> dict:
        return {
            "model": self.name,
            "n_classes": len(self.labels),
            "in_dim": self.in_dim,
            "seq_len": self.seq_len,
            "stage": self.checkpoint.get("stage"),
            "val_acc": self.checkpoint.get("val_acc"),
        }

    def predict_raw(self, raw: np.ndarray, top_k: int = 5) -> dict:
        """Classify raw frame landmarks and return the result shape used by index.html."""
        started = time.perf_counter()
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 277 or len(raw) == 0:
            raise ValueError(f"Invalid raw landmark clip shape: {raw.shape}.")
        detection = detection_rates(raw)
        _, left_hand, right_hand, _ = split_raw(raw)
        active = presence(left_hand) | presence(right_hand)
        if not active.any():
            raise ValueError("No hands were detected in this clip.")
        first, last = int(np.flatnonzero(active)[0]), int(np.flatnonzero(active)[-1]) + 1
        trimmed = raw[first:last]

        processed, info = preprocess_sequence(trimmed, self.preprocess_config)
        if processed is None:
            reason = info.get("reason", "preprocessing failed")
            raise ValueError(f"Could not prepare this clip for inference: {reason}.")
        if processed.shape != (self.seq_len, self.in_dim):
            raise ValueError(f"Unexpected processed sequence shape: {processed.shape}.")

        normalized = ((processed - self.mean) / (self.std + 1e-6)).astype(np.float32)
        tensor = torch.from_numpy(normalized[None]).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        values, indices = torch.topk(probabilities, min(max(1, top_k), len(self.labels)))
        return {
            "ok": True,
            "model": self.name,
            "top": [
                {"label": self.labels[int(i)], "prob": float(v)}
                for v, i in zip(values.cpu(), indices.cpu())
            ],
            "n_frames": int(len(raw)),
            "span": [first, last],
            "detection": detection,
            "seconds_processing": round(time.perf_counter() - started, 3),
        }

    def predict_video_report(self, video_path: Path, top_k: int = 5, flip: bool = False) -> dict:
        started = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("The uploaded video could not be decoded by OpenCV.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_features = []
        try:
            with LandmarkExtractor(image_mode=True) as extractor:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if flip:
                        frame = cv2.flip(frame, 1)
                    result = extractor.process(frame)
                    raw_features.append(extractor.to_feature_vector(result))
        finally:
            cap.release()
        if not raw_features:
            raise ValueError("The uploaded video contains no readable frames.")

        raw = np.asarray(raw_features, dtype=np.float32)
        report = self.predict_raw(raw, top_k)
        report.update(
            duration_s=round(len(raw) / fps, 3) if fps > 0 else None,
            fps=round(fps, 2) if fps > 0 else None,
            seconds_processing=round(time.perf_counter() - started, 3),
        )
        return report
