"""Quét chất lượng frame/video (không xóa file) và ghi quality.csv.

Dùng:  python scripts/04_video_quality.py
       python scripts/04_video_quality.py --data-dir data/hf_visign --limit 100

Kết quả: data/processed/visign/quality.csv  (label, stem, n_frames, n_bad, bad_ratio, keep, reasons)
Dùng làm đầu vào tùy chọn cho 05_build_dataset.py (--quality-csv).
"""
import argparse
import csv
import random
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr.config import ROOT
from slr.preprocess.quality import QualityConfig, analyze_video

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "visign" / "quality.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    videos = sorted(p for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit(f"Không thấy video trong {args.data_dir}. Chạy 03_extract_hf_dataset.py trước.")
    if args.limit and args.limit < len(videos):
        videos = sorted(random.Random(args.seed).sample(videos, args.limit))

    cfg = QualityConfig()
    rows = []
    for i, vp in enumerate(videos):
        r = analyze_video(vp, cfg)
        r.update(label=unicodedata.normalize("NFC", vp.parent.name), stem=vp.stem)
        rows.append(r)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(videos)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["label", "stem", "n_frames", "n_bad", "bad_ratio", "keep", "reasons"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n_drop = sum(not r["keep"] for r in rows)
    print(f"Xong {len(rows)} video. Đề xuất loại: {n_drop} ({n_drop / len(rows):.1%}). -> {out}")


if __name__ == "__main__":
    main()