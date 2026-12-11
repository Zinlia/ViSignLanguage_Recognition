"""Utilities for grouping and deduplicating ViSignLanguage-Video clips.

The dataset uses filenames such as:
    324567.mp4, 324567_1.mp4, 324567_2.mp4

All files sharing the same six-digit prefix belong to the same group. Grouping
is always useful for leakage-free splitting; physically/logically removing
variants is optional and should be done only after inspecting the reports.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np


_PREFIX_RE = re.compile(r"^(\d{6})")
_VARIANT_RE = re.compile(r"^(\d{6})(?:_(\d+))?$")
_LEGACY_SUFFIX_RE = re.compile(r"_\d+$")


def _stem(filename: str | Path) -> str:
    """Return the basename without its final extension."""
    return Path(str(filename).replace("\\", "/")).stem


def get_prefix(filename: str | Path) -> Optional[str]:
    """Return the leading six-digit video ID, or None when it is absent."""
    match = _PREFIX_RE.match(_stem(filename))
    return match.group(1) if match else None


def group_id(filename: str | Path, fallback: Optional[str] = None) -> str:
    """Get the split-group ID for a filename.

    Preferred rule: use the dataset's six-digit prefix. For filenames that do
    not follow that convention, use the manifest's existing group value when
    supplied; otherwise fall back to the legacy ``name_1 -> name`` rule.
    """
    prefix = get_prefix(filename)
    if prefix is not None:
        return prefix
    if fallback is not None and str(fallback).strip():
        return str(fallback).strip()
    return _LEGACY_SUFFIX_RE.sub("", _stem(filename))


def is_original(filename: str | Path) -> bool:
    """Whether the filename is the unnumbered six-digit original clip."""
    return bool(_VARIANT_RE.fullmatch(_stem(filename)) and "_" not in _stem(filename))


def _variant_order(filename: str | Path) -> tuple[int, int, str]:
    """Sort original first, then numbered variants in numeric order."""
    stem = _stem(filename)
    match = _VARIANT_RE.fullmatch(stem)
    if not match:
        return (1, 10**9, stem.casefold())
    suffix = match.group(2)
    return (0, int(suffix) if suffix is not None else 0, stem.casefold())


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def score_video(row: Mapping[str, object]) -> float:
    """Quality score following the author's heuristic.

    score = valid_frames * 2 + duration * 5 - error_ratio * 100

    If those video-quality fields are unavailable, fall back to detection
    coverage in the manifest. This fallback is only for tie-breaking; it is
    not claimed to be the author's original score.
    """
    has_quality_fields = any(
        key in row and row.get(key) not in (None, "")
        for key in ("valid_frames", "frames", "duration", "error_ratio")
    )
    if has_quality_fields:
        valid = _as_float(row.get("valid_frames", row.get("frames", 0)))
        duration = _as_float(row.get("duration", 0))
        error_ratio = _as_float(row.get("error_ratio", 0))
        return valid * 2.0 + duration * 5.0 - error_ratio * 100.0

    hand_rate = _as_float(row.get("hand_rate", 0))
    pose_rate = _as_float(row.get("pose_rate", 0))
    return hand_rate * 2.0 + pose_rate


def _choose_representative(
    keys: Sequence[str], scores: Optional[Mapping[str, float]] = None
) -> str:
    """Choose the original clip; if absent, choose the highest-scoring clip."""
    originals = sorted((k for k in keys if is_original(k)), key=_variant_order)
    if originals:
        return originals[0]

    scores = scores or {}
    # Highest score first; lexical order makes ties deterministic.
    return min(
        keys,
        key=lambda k: (-_as_float(scores.get(k, 0.0)), _variant_order(k)),
    )


def find_prefix_duplicates(
    keys: Sequence[str],
    labels: Mapping[str, str],
    scores: Optional[Mapping[str, float]] = None,
) -> dict[str, str]:
    """Find numbered variants sharing a six-digit prefix within each label.

    Returns ``{key_to_drop: representative_key}``. Clips with no six-digit
    prefix are left untouched. The representative is the original filename
    when present; otherwise it is the highest-scoring clip.
    """
    by_label_prefix: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in keys:
        prefix = get_prefix(key)
        if prefix is not None:
            by_label_prefix[(str(labels[key]), prefix)].append(key)

    duplicates: dict[str, str] = {}
    for group_keys in by_label_prefix.values():
        if len(group_keys) <= 1:
            continue
        representative = _choose_representative(group_keys, scores)
        for key in group_keys:
            if key != representative:
                duplicates[key] = representative
    return duplicates


def clip_signature(
    feat: np.ndarray,
    n: int = 12,
    dims: Optional[int] = None,
    presence_dims: int = 3,
) -> np.ndarray:
    """Create a fixed-length signature from a preprocessed ``(T, D)`` clip.

    By default, the final three presence flags are excluded. For the project's
    common ``(30, 328)`` representation this leaves 325 dimensions and yields
    a flattened signature with ``12 * 325 = 3900`` values.

    ``dims`` can explicitly set the number of leading feature dimensions to
    use; when provided, it takes precedence over ``presence_dims``.
    """
    from .landmarks import resample

    feat = np.asarray(feat)
    if feat.ndim != 2:
        raise ValueError(f"Expected feature array with shape (T, D), got {feat.shape}")
    if feat.shape[0] == 0:
        raise ValueError("Cannot build a signature from an empty sequence")
    if n <= 0:
        raise ValueError("n must be greater than zero")

    if dims is not None:
        if dims <= 0 or dims > feat.shape[1]:
            raise ValueError(f"dims={dims} is invalid for feature dimension {feat.shape[1]}")
        body = feat[:, :dims]
    else:
        if presence_dims < 0 or presence_dims >= feat.shape[1]:
            raise ValueError(
                f"presence_dims={presence_dims} is invalid for feature dimension {feat.shape[1]}"
            )
        body = feat[:, :-presence_dims] if presence_dims else feat

    if not np.isfinite(body).all():
        raise ValueError("Feature sequence contains NaN or infinite values")

    signature = resample(body, n)
    return np.asarray(signature, dtype=np.float32).reshape(-1)


def sig_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square distance between two equal-shaped signatures."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Signature shapes differ: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("Cannot compare empty signatures")
    return float(np.sqrt(np.mean(np.square(a - b), dtype=np.float64)))


def distance_report(
    sigs: Mapping[str, np.ndarray],
    groups: Mapping[str, str],
    labels: Mapping[str, str],
) -> dict:
    """Summarize within-group and between-group distances, per label.

    Pairwise RMS distances are computed with vectorized NumPy matrix
    operations, separately for each label. Only the upper triangle is used, so
    each unordered pair is counted once. Complexity remains O(N^2) in the
    number of samples per label, but Python-level pair loops are avoided.
    """
    by_label: dict[str, list[str]] = defaultdict(list)
    for key in sigs:
        if key not in groups or key not in labels:
            raise KeyError(f"Missing group or label metadata for {key!r}")
        by_label[str(labels[key])].append(key)

    same_parts: list[np.ndarray] = []
    diff_parts: list[np.ndarray] = []

    for keys in by_label.values():
        if len(keys) < 2:
            continue

        vectors = [np.asarray(sigs[key], dtype=np.float32).reshape(-1) for key in keys]
        dims = vectors[0].size
        if dims == 0 or any(v.size != dims for v in vectors):
            raise ValueError("All signatures must have the same non-zero dimension")
        if not all(np.isfinite(v).all() for v in vectors):
            raise ValueError("Signatures contain NaN or infinite values")

        matrix = np.stack(vectors, axis=0)
        # d(i,j)^2 = (||x_i||^2 + ||x_j||^2 - 2*x_i.x_j) / D
        norms = np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64)
        gram = matrix.astype(np.float64, copy=False) @ matrix.astype(np.float64, copy=False).T
        dist_sq = (norms[:, None] + norms[None, :] - 2.0 * gram) / dims
        np.maximum(dist_sq, 0.0, out=dist_sq)
        dist_matrix = np.sqrt(dist_sq)

        i, j = np.triu_indices(len(keys), k=1)
        pair_distances = dist_matrix[i, j]
        group_values = np.asarray([str(groups[key]) for key in keys], dtype=object)
        same_mask = group_values[i] == group_values[j]

        if np.any(same_mask):
            same_parts.append(pair_distances[same_mask])
        if np.any(~same_mask):
            diff_parts.append(pair_distances[~same_mask])

    same = np.concatenate(same_parts) if same_parts else np.empty(0, dtype=np.float64)
    diff = np.concatenate(diff_parts) if diff_parts else np.empty(0, dtype=np.float64)

    def summarize(values: np.ndarray) -> dict:
        if values.size == 0:
            return {}
        p5, p50, p95 = np.percentile(values, [5, 50, 95])
        return {
            "p5": round(float(p5), 6),
            "p50": round(float(p50), 6),
            "p95": round(float(p95), 6),
            "min": round(float(values.min()), 6),
            "max": round(float(values.max()), 6),
        }

    return {
        "n_same": int(same.size),
        "n_diff": int(diff.size),
        "same_group": summarize(same),
        "diff_group": summarize(diff),
    }


def find_near_duplicates(
    sigs: Mapping[str, np.ndarray],
    labels: Mapping[str, str],
    threshold: float,
    scores: Optional[Mapping[str, float]] = None,
) -> dict[str, str]:
    """Find near-duplicate clips within the same label.

    Returns ``{key_to_drop: representative_key}``. Representative selection
    follows the author's policy: prefer the unnumbered original; otherwise
    prefer the highest quality score. ``threshold`` is an RMS-distance cutoff.
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0")

    by_label: dict[str, list[str]] = defaultdict(list)
    for key in sigs:
        if key not in labels:
            raise KeyError(f"Missing label for {key!r}")
        by_label[str(labels[key])].append(key)

    duplicates: dict[str, str] = {}
    for keys in by_label.values():
        # Put originals first; for non-originals use quality score, then stable name.
        scores_map = scores or {}
        def representative_order(key: str) -> tuple[int, float, int, str]:
            variant_rank = _variant_order(key)[1]
            if is_original(key):
                # The original always wins when present, regardless of score.
                return (0, 0.0, variant_rank, _variant_order(key)[2])
            # Without an original, highest quality score wins; filename order
            # provides deterministic tie-breaking.
            return (
                1,
                -_as_float(scores_map.get(key, 0.0)),
                variant_rank,
                _variant_order(key)[2],
            )

        ordered = sorted(keys, key=representative_order)

        kept: list[str] = []
        for key in ordered:
            match = None
            for candidate in kept:
                if sig_distance(sigs[key], sigs[candidate]) < threshold:
                    match = candidate
                    break
            if match is None:
                kept.append(key)
            else:
                duplicates[key] = match

    return duplicates
