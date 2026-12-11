"""Đặc trưng từ chuỗi đã tiền xử lý (đầu ra của landmarks.preprocess_sequence).

 - feature_slices(): vị trí từng khối trong vector đặc trưng.
 - hand_angles(): góc gập 15 khớp ngón tay (0 = duỗi thẳng) + khoảng cách đầu ngón cái.
 - sequence_to_vector(): gộp cả chuỗi thành 1 vector cho SVM / Random Forest / XGBoost.
 - handshape_feedback(): so hình dạng tay với mẫu, nói rõ ngón nào sai (kiểu "ngón trỏ chưa duỗi").
"""
import numpy as np

from .config import N_BLEND
from .preprocess.landmarks import UPPER_POSE_IDX, PreprocessConfig
from typing import Optional

FINGER_CHAINS = {
    "thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20],
}
FINGER_VI = {"thumb": "ngón cái", "index": "ngón trỏ", "middle": "ngón giữa",
             "ring": "ngón áp út", "pinky": "ngón út"}
HAND_VI = {"lh": "tay trái", "rh": "tay phải"}


def feature_slices(cfg: Optional[PreprocessConfig] = None) -> dict:
    cfg = cfg or PreprocessConfig()
    d = 3 if cfg.use_z else 2
    sizes = [("pose", len(UPPER_POSE_IDX) * d), ("lh_body", 21 * d), ("rh_body", 21 * d),
             ("lh_shape", 21 * d), ("rh_shape", 21 * d), ("blend", N_BLEND), ("flags", 3)]
    out, i = {}, 0
    for name, n in sizes:
        out[name] = slice(i, i + n)
        i += n
    return out


def hand_present(block: np.ndarray) -> np.ndarray:
    """block: (T, 21*d) hệ cổ tay. Frame có tay khi không toàn 0."""
    return np.abs(block).sum(axis=1) > 0


def hand_angles(block: np.ndarray) -> np.ndarray:
    """(T, 21*d) -> (T, 15): góc gập (radian) tại 3 khớp của mỗi ngón. 0 = thẳng.

    Cần toạ độ 3D (use_z=True) để góc đáng tin cậy. Frame không có tay trả về 0.
    """
    T = len(block)
    pts = block.reshape(T, 21, -1)
    present = hand_present(block)
    out = np.zeros((T, 15), np.float32)
    k = 0
    for chain in FINGER_CHAINS.values():
        idx = [0] + chain
        for a in range(3):
            v1 = pts[:, idx[a + 1]] - pts[:, idx[a]]
            v2 = pts[:, idx[a + 2]] - pts[:, idx[a + 1]]
            cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
            out[:, k] = np.arccos(np.clip(cos, -1, 1))
            k += 1
    out[~present] = 0
    return out


def thumb_tip_distances(block: np.ndarray) -> np.ndarray:
    """(T, 21*d) -> (T, 4): khoảng cách đầu ngón cái tới đầu 4 ngón còn lại (đã chuẩn hóa theo lòng bàn tay)."""
    T = len(block)
    pts = block.reshape(T, 21, -1)
    out = np.stack([np.linalg.norm(pts[:, 4] - pts[:, t], axis=-1) for t in (8, 12, 16, 20)], axis=1)
    out[~hand_present(block)] = 0
    return out.astype(np.float32)


def hand_descriptor(block: np.ndarray) -> np.ndarray:
    """(T, 19): 15 góc khớp + 4 khoảng cách đầu ngón cái."""
    return np.concatenate([hand_angles(block), thumb_tip_distances(block)], axis=1)


def sequence_to_vector(seq: np.ndarray, cfg: Optional[PreprocessConfig] = None) -> np.ndarray:
    """(T, D) -> vector 1 chiều: thống kê theo thời gian + góc khớp + tốc độ cổ tay."""
    cfg = cfg or PreprocessConfig()
    sl = feature_slices(cfg)
    d = 3 if cfg.use_z else 2
    base = seq[:, :sl["flags"].start]
    parts = [base.mean(0), base.std(0), base.min(0), base.max(0), seq[:, sl["flags"]].mean(0)]
    for key in ("lh_shape", "rh_shape"):
        desc = hand_descriptor(seq[:, sl[key]])
        parts += [desc.mean(0), desc.std(0)]
    speeds = []
    for key in ("lh_body", "rh_body"):
        wrist = seq[:, sl[key]][:, :d]  # điểm 0 (cổ tay) trong hệ cơ thể
        v = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
        speeds += [v.mean(), v.max()]
    parts.append(np.array(speeds, np.float32))
    return np.concatenate(parts).astype(np.float32)


def _mean_flexion(seq: np.ndarray, key: str, sl: dict):
    """Tổng góc gập 3 khớp mỗi ngón (độ), trung bình trên các frame có tay. None nếu không có tay."""
    block = seq[:, sl[key]]
    pres = hand_present(block)
    if not pres.any():
        return None
    ang = np.degrees(hand_angles(block))[pres].mean(0).reshape(5, 3).sum(1)
    return dict(zip(FINGER_CHAINS, ang))


def handshape_feedback(learner: np.ndarray, reference: np.ndarray, cfg: Optional[PreprocessConfig] = None,
                       thr_deg: float = 25.0) -> list:
    """So hình dạng tay người học với mẫu, trả về danh sách lỗi theo ngón.

    thr_deg: ngưỡng chênh lệch tổng góc gập của một ngón. Giá trị 25 chỉ là điểm xuất phát,
    cần chỉnh lại bằng dữ liệu thật và đánh giá của giáo viên. Dùng khớp trung bình cả clip nên
    chỉ hợp với ký hiệu có hình dạng tay gần như giữ nguyên.
    """
    cfg = cfg or PreprocessConfig()
    sl = feature_slices(cfg)
    issues = []
    for key in ("lh_shape", "rh_shape"):
        a, b = _mean_flexion(learner, key, sl), _mean_flexion(reference, key, sl)
        if a is None or b is None:
            continue
        for finger in FINGER_CHAINS:
            diff = a[finger] - b[finger]
            if abs(diff) < thr_deg:
                continue
            what = "chưa duỗi thẳng" if diff > 0 else "gập chưa đủ"
            issues.append({"hand": key[:2], "finger": finger, "diff_deg": round(float(diff), 1),
                           "message": f"{HAND_VI[key[:2]].capitalize()}: {FINGER_VI[finger]} {what}"})
    return issues
