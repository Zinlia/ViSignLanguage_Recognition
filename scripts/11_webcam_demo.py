"""Demo webcam/video cho checkpoint PyTorch LSTM hoặc GRU.

Dùng:
    python scripts/11_lstm_webcam_demo.py
    python scripts/11_lstm_webcam_demo.py --camera 1 --ckpt models/lstm_best.pt
    python scripts/11_lstm_webcam_demo.py --video data/test_video.mp4

Webcam: mặc định tự ghi khi phát hiện tay, rồi dự đoán khi tay rời khung hình; Q thoát.
Video: xử lý toàn bộ file như một clip ký hiệu duy nhất.
Raw landmark được đưa qua cùng preprocess_sequence như bước build dataset,
tiếp đó chuẩn hóa bằng mean/std đã lưu trong checkpoint.
"""
import argparse
from datetime import datetime
import json
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slr.landmark_extractor import LandmarkExtractor
from slr.config import FEATURE_DIM
from slr.features import feature_slices
from slr.preprocess.landmarks import (
    UPPER_POSE_IDX,
    PreprocessConfig,
    detection_rates,
    presence,
    preprocess_sequence,
    split_raw,
)
from slr.visualize import HAND_CONNECTIONS, draw_result




def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Thử checkpoint LSTM/GRU bằng webcam hoặc video")
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "lstm_best.pt"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=Path, default=None,
                    help="đường dẫn tới video cần phân loại; mặc định dùng webcam")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--trigger", choices=("hand", "space"), default="hand",
                    help="hand: tự ghi khi thấy tay; space: bấm SPACE để ghi thủ công")
    ap.add_argument("--duration", type=float, default=10.0,
                    help="giới hạn tối đa mỗi đoạn (giây); 0 = không giới hạn / dừng SPACE thủ công")
    ap.add_argument("--release-frames", type=int, default=12,
                    help="số frame liên tiếp không thấy tay trước khi kết thúc đoạn tự động")
    ap.add_argument("--viz-dir", type=Path, default=ROOT / "outputs" / "predictions",
                    help="thư mục lưu ảnh landmark và dữ liệu mỗi lần dự đoán")
    ap.add_argument("--flip", action="store_true",
                    help="lật frame trước khi trích landmark; bật nếu dữ liệu train được trích với --flip")
    args = ap.parse_args()
    if args.duration < 0:
        ap.error("--duration phải >= 0")
    if args.release_frames < 1:
        ap.error("--release-frames phải >= 1")

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        sys.exit(f"Không thấy model: {ckpt}. Hãy train bằng scripts/07_train_sequence.py trước.")
    import torch
    from slr.models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location=device, weights_only=False)
    labels = state["labels"]
    num_features = int(state["in_dim"])
    mean = np.asarray(state["mean"], dtype=np.float32)
    std = np.asarray(state["std"], dtype=np.float32)
    if mean.shape != (num_features,) or std.shape != (num_features,):
        sys.exit("Mean/std trong checkpoint không khớp số đặc trưng.")
    seq_len = state.get("seq_len")
    if seq_len is None:
        # Older GRU checkpoints predate seq_len metadata; recover it from the dataset report.
        report_path = ROOT / "data" / "processed" / "build_report.json"
        if report_path.is_file():
            seq_len = json.loads(report_path.read_text(encoding="utf-8")).get("seq_len")
    if seq_len is None:
        sys.exit("Checkpoint chưa lưu seq_len; hãy build dataset hiện tại hoặc train lại model.")
    prep_cfg = PreprocessConfig(seq_len=int(seq_len))
    unicode_font = load_unicode_font(26)
    inference_model = build_model(state["model"], num_features, len(labels),
                                   hidden=int(state["hidden"]), layers=int(state.get("layers", 2)),
                                   dropout=float(state["dropout"])).to(device)
    inference_model.load_state_dict(state["state_dict"])
    inference_model.eval()

    class Predictor:
        """Compatibility adapter for the shared clip window inference helper."""
        def predict(self, batch, verbose=0):
            with torch.no_grad():
                x = torch.as_tensor(batch, dtype=torch.float32, device=device)
                return torch.softmax(inference_model(x), dim=1).cpu().numpy()

    model = Predictor()

    if args.video is not None:
        run_video(args.video, args.flip, model, prep_cfg, labels, num_features,
                  mean, std, unicode_font, args.viz_dir)
        return

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"Không mở được camera {args.camera}.")

    recording, buffer, prediction = False, [], None
    recording_started = None
    missing_hand_frames = 0
    started = time.time()
    try:
        # Dataset được trích theo từng frame độc lập; dùng IMAGE mode để khớp.
        with LandmarkExtractor(image_mode=True) as extractor:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Không đọc được frame từ webcam.")
                    break

                source = cv2.flip(frame, 1) if args.flip else frame
                result = extractor.process(source, int((time.time() - started) * 1000))
                hand_visible = bool(result.left_hand or result.right_hand)
                now = time.monotonic()

                if args.trigger == "hand":
                    if not recording and hand_visible:
                        recording, buffer, prediction = True, [], None
                        recording_started = now
                        missing_hand_frames = 0
                        print("Phát hiện tay — bắt đầu ghi ký hiệu.")
                    if recording:
                        buffer.append(extractor.to_feature_vector(result))
                        missing_hand_frames = 0 if hand_visible else missing_hand_frames + 1
                        elapsed = now - recording_started
                        hand_left = missing_hand_frames >= args.release_frames
                        hit_limit = args.duration > 0 and elapsed >= args.duration
                        if hand_left or hit_limit:
                            recording = False
                            prediction = predict(
                                model, buffer, prep_cfg, labels, num_features, mean, std,
                                args.viz_dir, "webcam",
                            )
                            missing_hand_frames = 0
                elif recording:
                    buffer.append(extractor.to_feature_vector(result))
                    elapsed = now - recording_started
                    if args.duration > 0 and elapsed >= args.duration:
                        recording = False
                        prediction = predict(
                            model, buffer, prep_cfg, labels, num_features, mean, std,
                            args.viz_dir, "webcam",
                        )

                show = draw_result(source.copy(), result)
                if not args.flip:
                    # Chỉ lật hình xem; feature vẫn lấy từ frame gốc như dữ liệu train.
                    show = cv2.flip(show, 1)
                if recording and args.trigger == "hand":
                    elapsed = now - recording_started
                    status = f"Tu dong ghi: {len(buffer)} frames | mat tay {missing_hand_frames}/{args.release_frames}"
                    if args.duration > 0:
                        status += f" | {max(0.0, args.duration - elapsed):.1f}s"
                elif recording and args.duration > 0:
                    remaining = max(0.0, args.duration - (now - recording_started))
                    status = f"Recording: {len(buffer)} frames | {remaining:.1f}s"
                elif recording:
                    status = f"Recording: {len(buffer)} frames | SPACE to stop"
                else:
                    status = "Tay vao khung hinh: tu dong bat dau" if args.trigger == "hand" else "SPACE: record a sign"
                cv2.putText(show, status, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, (0, 0, 255) if recording else (255, 255, 255), 2)
                if prediction is not None:
                    show = draw_unicode_text(show, prediction, (12, 52), unicode_font, (0, 255, 0))
                cv2.putText(show, "Q: thoat", (12, show.shape[0] - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
                cv2.imshow("LSTM Sign Language Demo", show)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" ") and args.trigger == "space":
                    if recording and args.duration <= 0:
                        recording = False
                        prediction = predict(
                            model, buffer, prep_cfg, labels, num_features, mean, std,
                            args.viz_dir, "webcam",
                        )
                    elif not recording:
                        recording, buffer, prediction = True, [], None
                        recording_started = time.monotonic()
    finally:
        cap.release()
        cv2.destroyAllWindows()



def predict(model, buffer, prep_cfg, labels, num_features, mean, std,
            viz_dir, source_name, trim=True):
    if not buffer:
        return "Khong co frame de du doan"
    raw_full = np.stack(buffer).astype(np.float32)
    out = analyze_clip(model, raw_full, prep_cfg, mean, std, trim=trim)
    if "error" in out:
        return out["error"]
    probs = out["probs"]
    a, b = out["span"]
    print(f"Doan ky hieu dung de du doan: frame {a}-{b} / {len(raw_full)}")
    order = np.argsort(probs)[::-1][:3]
    prediction = " | ".join(f"{labels[i]} {probs[i]:.1%}" for i in order)
    save_prediction_artifacts(out["raw_used"], out["seq_used"], probs, labels,
                              prep_cfg, viz_dir, source_name)
    return prediction


def analyze_clip(model, raw, prep_cfg, mean, std, trim=True):
    """Preprocess one recorded clip and return its class probabilities.

    Trim idle frames before/after the sign using the hand-presence fields from
    the raw landmark vector. The remaining clip follows the same
    ``preprocess_sequence`` path used to build the training dataset.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != FEATURE_DIM or len(raw) == 0:
        return {"error": f"Dữ liệu landmark không hợp lệ: shape={raw.shape}."}

    raw_used = raw
    start, end = 0, len(raw)
    if trim:
        _, left_hand, right_hand, _ = split_raw(raw)
        active = presence(left_hand) | presence(right_hand)
        if not active.any():
            return {"error": "Không phát hiện tay trong đoạn ghi. Hãy đưa tay vào khung hình rồi thử lại."}
        start, end = int(np.flatnonzero(active)[0]), int(np.flatnonzero(active)[-1]) + 1
        raw_used = raw[start:end]

    seq, info = preprocess_sequence(raw_used, prep_cfg)
    if seq is None:
        reason = info.get("reason", "không thể tiền xử lý clip")
        return {"error": f"Không thể xử lý clip ({reason}). Hãy kiểm tra ánh sáng, tư thế và landmark."}

    if seq.shape[1] != len(mean) or len(mean) != len(std):
        return {"error": f"Số chiều đặc trưng không khớp checkpoint: seq={seq.shape[1]}, mean={len(mean)}, std={len(std)}."}
    normalized = ((seq - mean) / (std + 1e-6)).astype(np.float32)
    probs = model.predict(normalized[None, ...])[0]
    return {
        "probs": np.asarray(probs, dtype=np.float32),
        "span": (start, end),
        "raw_used": raw_used,
        "seq_used": seq,
    }

def run_video(video_path, flip, model, prep_cfg, labels, num_features, mean, std,
              unicode_font, viz_dir):
    """Recognize one complete video as a single sign clip."""
    video_path = Path(video_path)
    if not video_path.is_file():
        sys.exit(f"Khong tim thay video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Khong mo duoc video: {video_path}")

    buffer, last_source, last_result, frame_count = [], None, None, 0
    try:
        with LandmarkExtractor(image_mode=True) as extractor:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                source = cv2.flip(frame, 1) if flip else frame
                result = extractor.process(source)
                buffer.append(extractor.to_feature_vector(result))
                last_source, last_result = source, result
                frame_count += 1
    finally:
        cap.release()

    if not buffer:
        sys.exit("Video khong co frame doc duoc.")
    prediction = predict(model, buffer, prep_cfg, labels, num_features, mean, std,
                         viz_dir, video_path.name)
    print(f"Video: {video_path} ({frame_count} frames)")
    print(f"Top predictions: {prediction}")

    show = draw_result(last_source.copy(), last_result)
    if not flip:
        show = cv2.flip(show, 1)
    show = draw_unicode_text(show, prediction, (12, 52), unicode_font, (0, 255, 0))
    cv2.imshow("LSTM Video Recognition", show)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_prediction_artifacts(raw, seq, probs, labels, cfg, viz_dir, source_name):
    """Save a viz-like landmark diagnostic and exact model inputs for one inference."""
    viz_dir = Path(viz_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    source_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(source_name).stem).strip("_") or "clip"
    base = viz_dir / f"{stamp}_{source_slug}"
    np.savez_compressed(
        base.with_suffix(".npz"),
        raw_landmarks=np.asarray(raw, dtype=np.float32),
        processed_features=np.asarray(seq, dtype=np.float32),
        probabilities=np.asarray(probs, dtype=np.float32),
        labels=np.asarray(labels, dtype=str),
        source=np.asarray(str(source_name)),
    )

    slices = feature_slices(cfg)
    dim = 3 if cfg.use_z else 2
    pose, left_hand, right_hand, _ = split_raw(raw)
    left_present, right_present = presence(left_hand), presence(right_hand)
    raw_rates = detection_rates(raw)
    raw_t = np.linspace(0, 1, len(raw))
    out_t = np.linspace(0, 1, len(seq))
    top_ids = np.argsort(probs)[::-1][:5]
    pred_label = labels[int(top_ids[0])]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"Prediction: {pred_label} ({probs[top_ids[0]]:.1%}) | source: {source_name}",
                 fontsize=13)

    ax = axes[0, 0]
    for row, (mask, color, name) in enumerate((
        (left_present, "tab:green", "left raw"),
        (right_present, "tab:orange", "right raw"),
    )):
        ax.scatter(raw_t[mask], np.full(mask.sum(), 3 - row), color=color, s=12, label=name)
    for row, (key, color, name) in enumerate((
        ("lh_body", "tab:green", "left processed"),
        ("rh_body", "tab:orange", "right processed"),
    )):
        block = seq[:, slices[key]]
        mask = np.abs(block).sum(axis=1) > 0
        ax.scatter(out_t[mask], np.full(mask.sum(), 1.5 - row), color=color,
                   marker="s", s=15, label=name)
    ax.set(yticks=[], xlabel="normalized time", title="1. Hand detection")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    for hand, mask, color in ((left_hand, left_present, "tab:green"),
                              (right_hand, right_present, "tab:orange")):
        wrist = hand[:, 0, :2].copy()
        wrist[~mask] = np.nan
        ax.plot(raw_t, wrist[:, 0], color=color, label="x")
        ax.plot(raw_t, wrist[:, 1], color=color, linestyle="--", label="y")
    ax.set(title="2. Raw wrist positions", xlabel="normalized time")

    ax = axes[0, 2]
    for key, color, name in (("lh_body", "tab:green", "left"),
                             ("rh_body", "tab:orange", "right")):
        wrist = seq[:, slices[key]][:, :2].copy()
        mask = np.abs(seq[:, slices[key]]).sum(axis=1) > 0
        wrist[~mask] = np.nan
        ax.plot(out_t, wrist[:, 0], color=color, label=f"{name} x")
        ax.plot(out_t, wrist[:, 1], color=color, linestyle="--", label=f"{name} y")
    ax.set(title="3. Body-normalized wrist positions", xlabel="normalized time")
    ax.legend(fontsize=7)

    mid = len(seq) // 2
    ax = axes[1, 0]
    for key, color, offset in (("lh_shape", "tab:green", 0.0),
                               ("rh_shape", "tab:orange", 3.0)):
        block = seq[mid, slices[key]].reshape(21, dim)
        if np.abs(block).sum() == 0:
            continue
        pts = block[:, :2].copy()
        pts[:, 0] += offset
        draw_hand(ax, pts, color)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set(title="4. Hand shape at clip midpoint")

    ax = axes[1, 1]
    upper = seq[mid, slices["pose"]].reshape(len(UPPER_POSE_IDX), dim)
    ax.scatter(upper[:, 0], upper[:, 1], color="tab:blue", s=18)
    for a, b in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
        ax.plot([upper[a, 0], upper[b, 0]], [upper[a, 1], upper[b, 1]], color="tab:blue")
    for key, color in (("lh_body", "tab:green"), ("rh_body", "tab:orange")):
        block = seq[mid, slices[key]].reshape(21, dim)
        if np.abs(block).sum() > 0:
            draw_hand(ax, block[:, :2], color)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set(title="5. Body and hands at midpoint")

    ax = axes[1, 2]
    ax.axis("off")
    prediction_lines = [f"{rank}. {labels[int(i)]}: {probs[i]:.2%}" for rank, i in enumerate(top_ids, 1)]
    details = (
        "\n".join(prediction_lines)
        + f"\n\nraw frames: {len(raw)} -> model frames: {len(seq)}"
        + f"\nhand detection: {raw_rates['hand_rate']:.1%}"
        + f"\nleft: {raw_rates['left_rate']:.1%} | right: {raw_rates['right_rate']:.1%}"
        + f"\npose detection: {raw_rates['pose_rate']:.1%}"
    )
    ax.text(0, 1, details, va="top", family="monospace", fontsize=10)

    fig.tight_layout()
    fig.savefig(base.with_suffix(".png"), dpi=110)
    plt.close(fig)
    print(f"Landmark diagnostic saved: {base.with_suffix('.png')}")


def draw_hand(ax, points, color):
    for a, b in HAND_CONNECTIONS:
        ax.plot([points[a, 0], points[b, 0]], [points[a, 1], points[b, 1]],
                color=color, linewidth=1.3)
    ax.scatter(points[:, 0], points[:, 1], s=8, color=color)


def load_unicode_font(size):
    """Load a font with Vietnamese glyphs for Pillow overlays."""
    candidates = [
        ROOT / "assets" / "fonts" / "NotoSans-Regular.ttf",
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for font_path in candidates:
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    raise RuntimeError("Không tìm thấy font hỗ trợ tiếng Việt (Arial, Segoe UI hoặc Noto Sans).")


def draw_unicode_text(image_bgr, text, org, font, color):
    """OpenCV putText does not render Vietnamese; use Pillow for Unicode labels."""
    image_rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_rgb)
    draw.text(org, text, font=font, fill=(color[2], color[1], color[0]),
              stroke_width=1, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    main()
