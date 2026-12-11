"""Kiểm tra chất lượng frame và video TRƯỚC khi trích landmark.

Ý tưởng lấy từ pipeline làm sạch của tác giả dataset (process_dataset.ipynb): dùng các ngưỡng
về độ lệch chuẩn pixel, entropy, tỉ lệ cạnh, số màu duy nhất để phát hiện frame lỗi (trống,
đơn sắc), rồi xóa video có quá ít frame hợp lệ hoặc quá nhiều frame lỗi.

Lưu ý: đây là cài đặt lại của tôi theo cấu hình đã đọc được, KHÔNG phải bản sao code gốc.
 - Entropy tính trên histogram toàn ảnh (bản gốc dùng entropy cục bộ của skimage).
 - Cách kết hợp các điều kiện là lựa chọn của tôi (xem frame_bad_reasons).
Script này KHÔNG xóa file, chỉ gắn nhãn keep=True/False.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from skimage.filters.rank import entropy
from skimage.morphology import disk

import cv2
import numpy as np


@dataclass
class QualityConfig:
    std_thresh: float = 8.0        # std pixel < ngưỡng  => ảnh phẳng / đơn sắc
    entropy_thresh: float = 3.5    # entropy < ngưỡng    => ít cấu trúc
    edge_thresh: float = 0.01      # tỉ lệ pixel cạnh < ngưỡng => không có viền
    unique_thresh: int = 30        # số màu khác nhau < ngưỡng => gần như một màu
    min_valid_frames: int = 5      # video cần tối thiểu từng này frame hợp lệ
    max_error_ratio: float = 0.70  # tỉ lệ frame lỗi tối đa


def frame_metrics(frame_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    gray_uint8 = gray.astype(np.uint8)
    local_entropy = entropy(
        gray_uint8,
        disk(5)
    )
    entropy_mean = float(local_entropy.mean())
    edges = cv2.Canny(gray, 100, 200)
    b, g, r = cv2.split(frame_bgr)
    packed = (b.astype(np.uint32) << 16) | (g.astype(np.uint32) << 8) | r.astype(np.uint32)
    
    return {
        "std": float(gray.std()),
        "entropy": entropy_mean,
        "edge_ratio": float((edges > 0).mean()),
        "unique_colors": int(np.unique(packed).size),
    }


def frame_bad_reasons(m, cfg):
    """
    Đánh dấu frame lỗi nếu ít nhất 3/4 chỉ số chất lượng thấp.
    Logic theo process_dataset.ipynb của tác giả.
    """

    conditions = {
        "low_std": m["std"] < cfg.std_thresh,
        "low_entropy": m["entropy"] < cfg.entropy_thresh,
        "low_edge": m["edge_ratio"] < cfg.edge_thresh,
        "few_colors": m["unique_colors"] < cfg.unique_thresh,
    }

    # Frame chỉ bị xem là lỗi nếu >= 3/4 tiêu chí
    bad_count = sum(conditions.values())

    if bad_count >= 3:
        return [
            name for name, is_bad in conditions.items()
            if is_bad
        ]

    return []



def analyze_video(path, cfg: Optional[QualityConfig] = None) -> dict:
    """Đọc toàn bộ frame của video và đánh giá. Không sửa hay xóa file."""
    cfg = cfg or QualityConfig()
    cap = cv2.VideoCapture(str(path))
    n, n_bad, why = 0, 0, Counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        reasons = frame_bad_reasons(frame_metrics(frame), cfg)
        if reasons:
            n_bad += 1
            why.update(reasons)
    cap.release()

    if n == 0:
        return {"n_frames": 0, "n_bad": 0, "bad_ratio": 1.0, "keep": False,
                "reasons": "unreadable"}
    n_valid = n - n_bad
    bad_ratio = n_bad / n
    keep = n_valid >= cfg.min_valid_frames and bad_ratio <= cfg.max_error_ratio
    return {
        "n_frames": n, "n_bad": n_bad, "bad_ratio": round(bad_ratio, 3), "keep": keep,
        "reasons": ";".join(f"{k}:{v}" for k, v in sorted(why.items())),
    }