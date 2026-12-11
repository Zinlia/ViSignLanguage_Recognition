"""Build the supervised VSL dataset from manifest + raw landmark .npy files.

Pipeline:
  1. Read labeled clips from the requested source split(s) (default: train).
  2. Filter by hand/pose detection rates and optional quality.csv.
  3. Preprocess raw landmarks into fixed-length sequences.
  4. Optionally deduplicate by six-digit filename prefix.
  5. Optionally detect near-duplicates using landmark signatures.
  6. Split by group so variants from the same source cannot leak across sets.
  7. Save visign_ready.npz, labels.json, and build_report.json.

Examples:
    python scripts/05_build_dataset.py
    python scripts/05_build_dataset.py --min-hand-rate 0.5 --min-pose-rate 0.5
    python scripts/05_build_dataset.py --prefix-dedup --quality-csv data/processed/visign/quality.csv
    python scripts/05_build_dataset.py --dedup-thr 0.05 --distance-report

Important:
  - Grouping by prefix is always enabled for splitting, even when deduplication
    is disabled.
  - Prefix deduplication is OFF by default to preserve augmentation diversity.
  - Use --splits train for supervised training. public_test/private_test should
    not be used to fit or tune the model.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slr.config import ROOT  # noqa: E402
from slr.preprocess.dedup import (  # noqa: E402
    clip_signature,
    distance_report,
    find_near_duplicates,
    find_prefix_duplicates,
    group_id,
    score_video,
)
from slr.preprocess.landmarks import (  # noqa: E402
    PreprocessConfig,
    feature_dim,
    preprocess_sequence,
)
from slr.preprocess.splits import (  # noqa: E402
    check_no_leak,
    group_stratified_split,
    split_report,
)


def normalize_label(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value or "").strip())


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def parse_bool(value: Any, default: bool = True) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "keep"}


def load_quality_csv(path: str) -> dict[tuple[str, str], dict[str, str]]:
    """Load quality rows indexed by (normalized label, filename stem).

    Supports either a ``stem`` column or a path-like ``filepath``, ``file``,
    or ``filename`` column. A blank label is stored as a fallback key.
    """
    if not path:
        return {}

    quality_path = Path(path)
    if not quality_path.exists():
        raise FileNotFoundError(f"quality.csv not found: {quality_path}")

    result: dict[tuple[str, str], dict[str, str]] = {}
    with quality_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            label = normalize_label(row.get("label", ""))
            raw_name = (
                row.get("stem")
                or row.get("file")
                or row.get("filepath")
                or row.get("filename")
                or ""
            )
            stem = Path(str(raw_name).replace("\\", "/")).stem
            if stem:
                result[(label, stem)] = row
    return result


def lookup_quality(
    quality: dict[tuple[str, str], dict[str, str]], label: str, stem: str
) -> dict[str, str]:
    return quality.get((label, stem), quality.get(("", stem), {}))


def build_quality_score(row: dict[str, Any], quality_row: dict[str, str]) -> float:
    """Score a clip using the author's fields, with manifest fallback."""
    merged: dict[str, Any] = dict(row)
    # Quality report values take precedence when present.
    merged.update({k: v for k, v in quality_row.items() if v not in (None, "")})
    return score_video(merged)


def apply_duplicate_map(
    X: list[np.ndarray],
    meta: list[dict[str, Any]],
    duplicate_map: dict[str, str],
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Remove records whose key appears on the left side of duplicate_map."""
    if not duplicate_map:
        return X, meta
    keep_indices = [i for i, item in enumerate(meta) if item["key"] not in duplicate_map]
    return [X[i] for i in keep_indices], [meta[i] for i in keep_indices]


def make_signatures(
    X: list[np.ndarray], meta: list[dict[str, Any]]
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str], dict[str, float]]:
    sigs: dict[str, np.ndarray] = {}
    labels: dict[str, str] = {}
    groups: dict[str, str] = {}
    scores: dict[str, float] = {}
    for features, item in zip(X, meta):
        key = item["key"]
        sigs[key] = clip_signature(features)
        labels[key] = item["label"]
        groups[key] = item["group"]
        scores[key] = item["quality_score"]
    return sigs, labels, groups, scores


def parse_args() -> argparse.Namespace:
    base = ROOT / "data" / "processed"
    visign_dir = base / "visign"

    parser = argparse.ArgumentParser(
        description="Build fixed-length VSL landmark sequences and group-based splits."
    )
    parser.add_argument("--manifest", default=str(visign_dir / "manifest.csv"))
    parser.add_argument("--npy-root", default=str(visign_dir))
    parser.add_argument("--out", default=str(base / "visign_ready.npz"))
    parser.add_argument("--quality-csv", default="")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="source split(s) to read; default: train",
    )
    parser.add_argument("--min-hand-rate", type=float, default=0.5)
    parser.add_argument("--min-pose-rate", type=float, default=0.5)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument(
        "--prefix-dedup",
        action="store_true",
        help="keep one representative per six-digit prefix and label (off by default)",
    )
    parser.add_argument(
        "--dedup-thr",
        type=float,
        default=0.0,
        help="landmark RMS near-duplicate threshold; 0 disables near-dedup",
    )
    parser.add_argument(
        "--distance-report",
        action="store_true",
        help="print same-group vs different-group distance statistics",
    )
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0 <= args.min_hand_rate <= 1 or not 0 <= args.min_pose_rate <= 1:
        raise SystemExit("min-hand-rate và min-pose-rate phải nằm trong [0, 1].")
    if args.seq_len <= 0:
        raise SystemExit("seq-len phải lớn hơn 0.")
    if args.dedup_thr < 0:
        raise SystemExit("dedup-thr không được âm.")
    if args.val < 0 or args.test < 0 or args.val + args.test >= 1:
        raise SystemExit("val/test phải >= 0 và tổng val + test phải < 1.")

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise SystemExit(f"Không tìm thấy manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    print(f"Manifest: {len(rows)} video")

    quality = load_quality_csv(args.quality_csv)
    quality_enabled = bool(args.quality_csv)
    print(f"Nguồn split được sử dụng: {args.splits}")

    drop = Counter()
    cfg = PreprocessConfig(seq_len=args.seq_len)
    X: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []

    npy_root = Path(args.npy_root)
    for row_number, row in enumerate(rows, start=2):
        file_value = str(row.get("file", "")).strip()
        if not file_value:
            drop["missing_file_field"] += 1
            continue

        source_split = str(row.get("split", "")).strip()
        if args.splits and source_split not in args.splits:
            drop["other_split"] += 1
            continue

        label = normalize_label(row.get("label", ""))
        if not label:
            drop["no_label"] += 1
            continue

        hand_rate = parse_float(row.get("hand_rate"), default=-1.0)
        pose_rate = parse_float(row.get("pose_rate"), default=-1.0)
        if hand_rate < 0:
            drop["missing_hand_rate"] += 1
            continue
        if pose_rate < 0:
            drop["missing_pose_rate"] += 1
            continue
        if hand_rate < args.min_hand_rate:
            drop["low_hand_rate"] += 1
            continue
        if pose_rate < args.min_pose_rate:
            drop["low_pose_rate"] += 1
            continue

        stem = Path(file_value.replace("\\", "/")).stem
        quality_row = lookup_quality(quality, label, stem) if quality_enabled else {}
        if quality_enabled and not quality_row:
            drop["quality_row_missing"] += 1
        if quality_row and "keep" in quality_row and not parse_bool(quality_row.get("keep")):
            drop["bad_video_quality"] += 1
            continue

        npy_path = npy_root / file_value
        if not npy_path.exists():
            drop["missing_npy"] += 1
            continue

        try:
            raw_features = np.load(npy_path, allow_pickle=False)
            features, info = preprocess_sequence(raw_features, cfg)
        except Exception as exc:  # Continue building; details are recorded for diagnosis.
            drop["load_or_preprocess_error"] += 1
            if drop["load_or_preprocess_error"] <= 5:
                print(f"[WARN] Dòng manifest {row_number}, {file_value}: {exc}")
            continue

        if features is None:
            reason = info.get("reason", "fail") if isinstance(info, dict) else "fail"
            drop[f"preprocess_{reason}"] += 1
            continue

        # The six-digit prefix is authoritative for this dataset. Existing
        # manifest group is used only for names without that convention.
        group = group_id(file_value, fallback=row.get("group"))
        key = file_value.replace("\\", "/")
        quality_score = build_quality_score(row, quality_row)

        X.append(np.asarray(features, dtype=np.float32))
        meta.append(
            {
                "label": label,
                "group": group,
                "file": file_value,
                "key": key,
                "quality_score": quality_score,
            }
        )

    if not X:
        raise SystemExit(
            "Không còn mẫu nào sau khi lọc. Kiểm tra manifest/npy-root/split; "
            "hoặc giảm min-hand-rate, min-pose-rate."
        )

    print(f"Còn {len(X)} mẫu sau lọc chất lượng và preprocessing.")
    print(f"Các mẫu bị loại theo lý do: {dict(drop)}")

    dedup_report: dict[str, Any] = {
        "prefix_dedup_enabled": bool(args.prefix_dedup),
        "near_dedup_threshold": float(args.dedup_thr),
        "prefix_duplicates": 0,
        "near_duplicates": 0,
        "distance_report": None,
        "duplicate_examples": {},
    }

    # Build signatures once if a distance report or landmark-based dedup is requested.
    need_signatures = args.distance_report or args.dedup_thr > 0
    if need_signatures:
        sigs, sig_labels, sig_groups, sig_scores = make_signatures(X, meta)
        report = distance_report(sigs, sig_groups, sig_labels)
        dedup_report["distance_report"] = report
        print("Distance report (trước dedup):")
        print(json.dumps(report, ensure_ascii=False, indent=2))

    # Prefix dedup is optional. The group ID is still used for splitting
    # whether or not these records are removed.
    if args.prefix_dedup:
        keys = [item["key"] for item in meta]
        label_map = {item["key"]: item["label"] for item in meta}
        score_map = {item["key"]: item["quality_score"] for item in meta}
        prefix_dups = find_prefix_duplicates(keys, label_map, score_map)
        X, meta = apply_duplicate_map(X, meta, prefix_dups)
        dedup_report["prefix_duplicates"] = len(prefix_dups)
        dedup_report["duplicate_examples"].update(dict(list(prefix_dups.items())[:20]))
        drop["prefix_duplicate"] += len(prefix_dups)
        print(f"Prefix dedup: loại {len(prefix_dups)} bản, còn {len(X)} mẫu.")

    # Landmark near-dedup is performed after prefix dedup, so it can focus on
    # remaining visually similar clips, including clips with different IDs.
    if args.dedup_thr > 0 and X:
        sigs, sig_labels, sig_groups, sig_scores = make_signatures(X, meta)
        near_dups = find_near_duplicates(
            sigs,
            sig_labels,
            threshold=args.dedup_thr,
            scores=sig_scores,
        )
        X, meta = apply_duplicate_map(X, meta, near_dups)
        dedup_report["near_duplicates"] = len(near_dups)
        dedup_report["duplicate_examples"].update(dict(list(near_dups.items())[:20]))
        drop["near_duplicate"] += len(near_dups)
        print(f"Landmark near-dedup: loại {len(near_dups)} bản, còn {len(X)} mẫu.")

    if not X:
        raise SystemExit("Dedup đã loại hết dữ liệu; hãy kiểm tra threshold và cấu hình.")

    # Stable label indices.
    names = sorted({item["label"] for item in meta})
    label_to_id = {name: index for index, name in enumerate(names)}
    y = np.asarray([label_to_id[item["label"]] for item in meta], dtype=np.int64)
    groups = [item["group"] for item in meta]
    labels = [item["label"] for item in meta]

    # Keep the positional call compatible with the project's existing splits.py.
    split = group_stratified_split(labels, groups, args.val, args.test, args.seed)
    check_no_leak(groups, labels, split)
    split_summary = split_report(labels, split)

    print("Số mẫu mỗi tập:", split_summary.get("total", {}))
    missing_classes = split_summary.get("classes_missing_val_or_test", [])
    if missing_classes:
        print(
            f"[WARN] Có {len(missing_classes)} lớp thiếu validation hoặc test "
            "(có thể do mỗi lớp có quá ít group)."
        )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    X_array = np.stack(X).astype(np.float32, copy=False)
    split_array = np.asarray(split)
    group_array = np.asarray(groups, dtype=str)
    file_array = np.asarray([item["file"] for item in meta], dtype=str)

    np.savez_compressed(
        output_path,
        X=X_array,
        y=y,
        split=split_array,
        group=group_array,
        files=file_array,
    )

    labels_path = output_path.parent / "labels.json"
    labels_path.write_text(
        json.dumps(names, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "n_samples": int(len(X)),
        "n_classes": int(len(names)),
        "feature_dim": int(feature_dim(cfg)),
        "seq_len": int(args.seq_len),
        "source_splits": args.splits,
        "min_hand_rate": float(args.min_hand_rate),
        "min_pose_rate": float(args.min_pose_rate),
        "quality_csv": args.quality_csv or None,
        "dropped": dict(drop),
        "dedup": dedup_report,
        "split": split_summary,
        "per_class": dict(Counter(labels)),
        "files": {
            "dataset": str(output_path),
            "labels": str(labels_path),
        },
    }
    report_path = output_path.parent / "build_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nĐã lưu dataset: {output_path}")
    print(f"X={X_array.shape}, y={y.shape}, split={split_array.shape}")
    print(f"Labels: {labels_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
