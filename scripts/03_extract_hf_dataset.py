"""Tải ViSignLanguage-Video từ Hugging Face và trích landmark offline.

Dùng:
    python scripts/03_extract_hf_dataset.py --list-only            # chỉ in cấu trúc repo
    python scripts/03_extract_hf_dataset.py --splits train --limit 50
    python scripts/03_extract_hf_dataset.py --splits train         # toàn bộ train
    python scripts/03_extract_hf_dataset.py --flip                 # lật gương frame

Cấu trúc kỳ vọng: <split>/<nhãn>/<video>.mp4. Nếu video nằm thẳng trong thư mục split
(không có thư mục nhãn) thì nhãn để trống ("_unlabeled"), ví dụ tập private test.

Kết quả:
    data/processed/visign/<split>/<nhan_slug>/<video>.npy   (T, 277)
    data/processed/visign/manifest.csv   (split, nhãn, group, tỉ lệ phát hiện, ...)

`group` = ID gốc của video (bỏ hậu tố _1, _2, _3). Các bản cùng group nhiều khả năng là
bản sao/tăng cường nên PHẢI nằm chung một tập khi chia train/val/test.
"""
import argparse
import csv
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import zipfile
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr.config import ROOT
from slr.landmark_extractor import LandmarkExtractor

REPO = "star092304/ViSignLanguage-Video"
ZIP_NAME = "dataset.zip"
SPLIT_NAMES = {"train", "public_test", "private_test"}

EXTRACT_DIR = ROOT / "data" / "raw" / "visign_extracted"


def prepare_dataset():
    """Tải dataset.zip từ Hugging Face và giải nén."""

    zip_path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=ZIP_NAME,
    )

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    marker = EXTRACT_DIR / ".extracted"

    # Chỉ giải nén khi chưa giải nén thành công trước đó
    if not marker.exists():
        print(f"Đang giải nén: {zip_path}")
        print(f"Thư mục đích: {EXTRACT_DIR}")

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(EXTRACT_DIR)

        marker.touch()
        print("Giải nén hoàn tất!")

    return EXTRACT_DIR

def slugify(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def group_id(stem: str) -> str:
    return re.sub(r"_\d+$", "", stem)


def split_and_label(rel: Path):
    """rel = đường dẫn tương đối so với gốc repo."""
    parts = rel.parts
    split_idx = next(
        (
            i for i, p in enumerate(parts)
            if p.lower() in SPLIT_NAMES
        ),
        None,
    )

    if split_idx is None:
        return "", ""

    split = parts[split_idx].lower()

    # Phần còn lại sau split
    remaining = parts[split_idx + 1:]

    # split/label/video.mp4
    if len(remaining) >= 2:
        label = unicodedata.normalize("NFC", remaining[-2])
    else:
        # split/video.mp4
        label = ""

    return split, label


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "visign"))
    ap.add_argument("--limit", type=int, default=0, help="lấy mẫu ngẫu nhiên N video")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="chỉ xử lý các thư mục split này, vd: train")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Tải và giải nén dataset.zip
    local = prepare_dataset()

    # Tìm toàn bộ video trong dataset
    videos = sorted(local.rglob("*.mp4"))

    # Phân loại split và label
    info = {
        vp: split_and_label(vp.relative_to(local))
        for vp in videos
    }

    # Loại video không thuộc 3 split chính
    videos = [
        vp for vp in videos
        if info[vp][0] in SPLIT_NAMES
    ]

    print(f"Gốc dataset: {local}")
    print(f"Tìm thấy {len(videos)} video")

    by_split = Counter(s for s, _ in info.values())
    print(f"Gốc repo: {local}")
    print(f"Tổng {len(videos)} video. Theo thư mục split:")
    for s, n in by_split.items():
        labels = {l for (sp, l) in info.values() if sp == s}
        print(f"  {s or '(gốc)'}: {n} video, {len(labels)} nhãn khác nhau"
              f"{'  <- KHÔNG có thư mục nhãn' if labels == {''} else ''}")
    if args.list_only:
        return

    if args.splits:
        videos = [v for v in videos if info[v][0] in args.splits]
    if args.limit and args.limit < len(videos):
        videos = random.Random(args.seed).sample(videos, args.limit)
        videos.sort()
    print(f"Sẽ xử lý {len(videos)} video")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []

    with LandmarkExtractor(image_mode=True) as ext:
        for i, vp in enumerate(videos):
            split, label = info[vp]
            frames = read_frames(vp)
            if not frames:
                bad.append(str(vp))
                continue

            feats, hand_any, left, right, face, pose = [], 0, 0, 0, 0, 0
            for fr in frames:
                if args.flip:
                    fr = cv2.flip(fr, 1)
                r = ext.process(fr)
                feats.append(ext.to_feature_vector(r))
                left += bool(r.left_hand)
                right += bool(r.right_hand)
                hand_any += bool(r.left_hand or r.right_hand)
                face += bool(r.face)
                pose += bool(r.pose)

            arr = np.stack(feats).astype(np.float32)
            slug = slugify(label) or "_unlabeled"
            d = out_root / (split or "_root") / slug
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{vp.stem}.npy", arr)

            n = len(frames)
            rows.append({
                "split": split, "label": label, "label_slug": slug,
                "file": f"{split or '_root'}/{slug}/{vp.stem}.npy",
                "group": group_id(vp.stem), "n_frames": n,
                "hand_rate": round(hand_any / n, 3),
                "left_rate": round(left / n, 3), "right_rate": round(right / n, 3),
                "face_rate": round(face / n, 3), "pose_rate": round(pose / n, 3),
            })
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(videos)}")

    if rows:
        with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        hr = np.array([r["hand_rate"] for r in rows])
        print(f"\nXong {len(rows)} video. Không đọc được: {len(bad)}")
        print("Theo split:", dict(Counter(r["split"] for r in rows)))
        print(f"Tỉ lệ frame có tay (trung bình): {hr.mean():.2%}")
        print(f"Video có hand_rate < 0.5: {(hr < 0.5).sum()}")
    print("Manifest:", out_root / "manifest.csv")


if __name__ == "__main__":
    main()
