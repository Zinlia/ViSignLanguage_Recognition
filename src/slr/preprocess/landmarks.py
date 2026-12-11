"""Tiền xử lý chuỗi landmark (Bước 3): nội suy frame mất, làm mượt, chuẩn hóa, resample.

Đầu vào : mảng thô (T, 277) do LandmarkExtractor.to_feature_vector tạo ra
          = pose(99) + tay trái(63) + tay phải(63) + blendshape(52). Landmark không phát hiện = 0.
Đầu ra  : (seq_len, D) với D = feature_dim(cfg), gồm
          - 7 điểm thân trên (mũi, vai, khuỷu, cổ tay) trong hệ quy chiếu cơ thể
          - mỗi tay trong hệ quy chiếu cơ thể  (thông tin VỊ TRÍ)
          - mỗi tay trong hệ quy chiếu cổ tay  (thông tin HÌNH DẠNG, bất biến vị trí/kích thước)
          - 52 blendshape mặt
          - 3 cờ có mặt (tay trái, tay phải, mặt)

QUAN TRỌNG: dùng CÙNG hàm này cho dữ liệu huấn luyện và cho webcam khi chạy thật.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..config import FEATURE_DIM, N_BLEND, N_HAND, N_POSE

UPPER_POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # mũi, vai T/P, khuỷu T/P, cổ tay T/P
L_SHOULDER, R_SHOULDER = 11, 12


@dataclass
class PreprocessConfig:
    seq_len: int = 30          # độ dài chuỗi đầu ra
    max_gap: int = 5           # chỉ nội suy khoảng mất tối đa từng này frame liên tiếp
    smooth_window: int = 3     # cửa sổ làm mượt (số lẻ). 1 = tắt
    use_z: bool = True         # giữ toạ độ z (MediaPipe z kém tin cậy hơn x, y)
    aspect: float = 1.0        # width/height của video, để đưa x, y về cùng đơn vị
    min_shoulder_width: float = 1e-3


def feature_dim(cfg: Optional[PreprocessConfig] = None) -> int:
    cfg = cfg or PreprocessConfig()
    d = 3 if cfg.use_z else 2
    return len(UPPER_POSE_IDX) * d + 4 * 21 * d + N_BLEND + 3


def split_raw(raw: np.ndarray):
    pose = raw[:, :N_POSE].reshape(-1, 33, 3).copy()
    lh = raw[:, N_POSE:N_POSE + N_HAND].reshape(-1, 21, 3).copy()
    rh = raw[:, N_POSE + N_HAND:N_POSE + 2 * N_HAND].reshape(-1, 21, 3).copy()
    blend = raw[:, N_POSE + 2 * N_HAND:].copy()
    return pose, lh, rh, blend


def presence(x: np.ndarray) -> np.ndarray:
    """Frame có dữ liệu khi không phải toàn số 0 (quy ước của extractor)."""
    return np.abs(x.reshape(len(x), -1)).sum(axis=1) > 0


def interpolate_missing(x: np.ndarray, present: np.ndarray, max_gap: int):
    """Nội suy tuyến tính các khoảng mất <= max_gap frame. Trả về (x_mới, present_mới).

    Khoảng mất ở đầu/cuối chuỗi được điền bằng giá trị gần nhất. Khoảng dài hơn max_gap
    giữ nguyên là 'mất' (không bịa dữ liệu).
    """
    T = len(x)
    out = np.ascontiguousarray(x.copy())
    pres = present.copy()
    if not present.any():
        return out, pres
    src = x.reshape(T, -1)
    dst = out.reshape(T, -1)
    t = 0
    while t < T:
        if present[t]:
            t += 1
            continue
        s = t
        while t < T and not present[t]:
            t += 1
        e = t  # khoảng mất [s, e)
        if e - s > max_gap:
            continue
        left = s - 1 if s > 0 else None
        right = e if e < T else None
        if left is not None and right is not None:
            w = (np.arange(s, e) - left) / (right - left)
            dst[s:e] = src[left] * (1 - w[:, None]) + src[right] * w[:, None]
        elif left is not None:
            dst[s:e] = src[left]
        else:
            dst[s:e] = src[right]
        pres[s:e] = True
    return out, pres


def smooth(x: np.ndarray, present: np.ndarray, window: int) -> np.ndarray:
    """Trung bình trượt có trọng số, chỉ dùng các frame có dữ liệu."""
    window = int(window) | 1  # ép về số lẻ
    if window <= 1 or len(x) < 2:
        return x
    T = len(x)
    f = x.reshape(T, -1).astype(np.float64)
    w = present.astype(np.float64)
    pad, k = window // 2, np.ones(window)
    den = np.convolve(np.pad(w, pad), k, "valid")[:, None]
    num = np.stack(
        [np.convolve(np.pad(f[:, j] * w, pad), k, "valid") for j in range(f.shape[1])], axis=1
    )
    out = np.where((den > 0) & present[:, None], num / np.maximum(den, 1e-9), f)
    return out.reshape(x.shape).astype(x.dtype)


def resample(x: np.ndarray, n_out: int) -> np.ndarray:
    """Co giãn chuỗi theo thời gian về n_out frame bằng nội suy tuyến tính."""
    T = len(x)
    if T == n_out:
        return x
    if T == 1:
        return np.repeat(x, n_out, axis=0)
    pos = np.linspace(0, T - 1, n_out)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0).reshape(-1, *([1] * (x.ndim - 1)))
    return x[i0] * (1 - w) + x[i1] * w


def detection_rates(raw: np.ndarray) -> dict:
    pose, lh, rh, blend = split_raw(np.asarray(raw, np.float32))
    lp, rp = presence(lh), presence(rh)
    return {
        "hand_rate": float((lp | rp).mean()), "left_rate": float(lp.mean()),
        "right_rate": float(rp.mean()), "pose_rate": float(presence(pose).mean()),
        "face_rate": float(presence(blend).mean()),
    }


def _hand_shape(h: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Tay trong hệ quy chiếu cổ tay, chia cho độ dài cổ tay -> khớp ngón giữa."""
    rel = h - h[:, 0:1, :]
    size = np.maximum(np.linalg.norm(rel[:, 9, :2], axis=1), 1e-4)
    rel = rel / size[:, None, None]
    rel[~present] = 0
    return rel


def preprocess_sequence(raw: np.ndarray, cfg: Optional[PreprocessConfig] = None):
    """raw (T, 277) -> (features (seq_len, D), info). features=None nếu không dùng được."""
    cfg = cfg or PreprocessConfig()
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != FEATURE_DIM or raw.shape[0] == 0:
        return None, {"ok": False, "reason": "bad_shape"}

    info = detection_rates(raw)
    info["n_in"] = int(raw.shape[0])

    pose, lh, rh, blend = split_raw(raw)
    for a in (pose, lh, rh):          # đưa x về cùng đơn vị với y
        a[..., 0] *= cfg.aspect
    pp, lp, rp, fp = presence(pose), presence(lh), presence(rh), presence(blend)

    pose, pp = interpolate_missing(pose, pp, cfg.max_gap)
    lh, lp = interpolate_missing(lh, lp, cfg.max_gap)
    rh, rp = interpolate_missing(rh, rp, cfg.max_gap)
    blend, fp = interpolate_missing(blend, fp, cfg.max_gap)

    pose = smooth(pose, pp, cfg.smooth_window)
    lh = smooth(lh, lp, cfg.smooth_window)
    rh = smooth(rh, rp, cfg.smooth_window)
    blend = smooth(blend, fp, cfg.smooth_window)

    # --- hệ quy chiếu cơ thể: gốc = giữa hai vai, tỉ lệ = độ rộng vai (trung vị cả clip) ---
    ls, rs = pose[:, L_SHOULDER], pose[:, R_SHOULDER]
    width = np.linalg.norm((ls - rs)[:, :2], axis=1)
    valid = pp & (width > cfg.min_shoulder_width)
    if not valid.any():
        info.update(ok=False, reason="no_pose")
        return None, info
    scale = float(np.median(width[valid]))
    origin, _ = interpolate_missing((ls + rs) / 2, valid, 10 ** 6)

    def to_body(p, pres):
        out = (p - origin[:, None, :]) / scale
        out[~pres] = 0
        return out

    pose_up = to_body(pose[:, UPPER_POSE_IDX], pp)
    lh_body, rh_body = to_body(lh, lp), to_body(rh, rp)
    lh_shape, rh_shape = _hand_shape(lh, lp), _hand_shape(rh, rp)

    sel = slice(0, 3 if cfg.use_z else 2)
    T = len(raw)
    feats = np.concatenate([
        pose_up[..., sel].reshape(T, -1),
        lh_body[..., sel].reshape(T, -1), rh_body[..., sel].reshape(T, -1),
        lh_shape[..., sel].reshape(T, -1), rh_shape[..., sel].reshape(T, -1),
        blend,
    ], axis=1)
    flags = np.stack([lp, rp, fp], axis=1).astype(np.float32)

    feats = resample(feats, cfg.seq_len)
    flags = (resample(flags, cfg.seq_len) > 0.5).astype(np.float32)
    out = np.concatenate([feats, flags], axis=1).astype(np.float32)

    ok = bool(lp.any() or rp.any())
    info.update(ok=ok, reason="" if ok else "no_hand")
    return (out if ok else None), info