"""Chia train/val/test theo NHÓM (group) và phân tầng theo nhãn, tránh rò rỉ dữ liệu."""
import random
from collections import defaultdict

import numpy as np


def group_stratified_split(labels, groups, val_frac=0.15, test_frac=0.15, seed=0):
    """Với mỗi nhãn, chia các group (không chia từng video) vào train/val/test.

    Lớp có < 3 group: toàn bộ vào train (không đủ để có val/test), sẽ được báo trong
    split_report. Trả về mảng chuỗi 'train'/'val'/'test' cùng độ dài với labels.
    """
    labels, groups = list(labels), list(groups)
    assert len(labels) == len(groups)
    rng = random.Random(seed)
    by_label = defaultdict(lambda: defaultdict(list))
    for i, (l, g) in enumerate(zip(labels, groups)):
        by_label[l][g].append(i)

    split = np.array(["train"] * len(labels), dtype=object)
    for l in sorted(by_label):
        gs = sorted(by_label[l])
        rng.shuffle(gs)
        n = len(gs)
        if n < 3:
            continue
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        while n_test + n_val >= n:  # luôn chừa ít nhất 1 group cho train
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        for g in gs[:n_test]:
            split[by_label[l][g]] = "test"
        for g in gs[n_test:n_test + n_val]:
            split[by_label[l][g]] = "val"
    return split.astype(str)


def check_no_leak(groups, labels, split):
    """Báo lỗi nếu cùng (nhãn, group) xuất hiện ở hơn một tập."""
    seen = defaultdict(set)
    for l, g, s in zip(labels, groups, split):
        seen[(l, g)].add(s)
    bad = [k for k, v in seen.items() if len(v) > 1]
    assert not bad, f"Rò rỉ dữ liệu ở {len(bad)} group, ví dụ: {bad[:3]}"


def split_report(labels, split):
    """Số mẫu mỗi tập và danh sách lớp thiếu val/test."""
    counts = defaultdict(lambda: defaultdict(int))
    for l, s in zip(labels, split):
        counts[l][s] += 1
    total = {s: int((np.asarray(split) == s).sum()) for s in ("train", "val", "test")}
    missing = sorted(l for l, c in counts.items() if c["val"] == 0 or c["test"] == 0)
    return {"total": total, "classes_missing_val_or_test": missing}