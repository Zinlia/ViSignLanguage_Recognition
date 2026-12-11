# %% [markdown]
# # VSL — Train GRU / LSTM trên landmark MediaPipe (`visign_ready.npz`)
#
# File này viết theo dạng "percent format" (`# %%`):
# - Chạy như script:   `python scripts/07_train_sequence.py --model gru`
# - Mở như notebook:   VS Code / Jupytext / Kaggle (mỗi `# %%` là một cell).
#
# Quy trình (theo cấu trúc notebook `lstm-baseline`):
# 0 Cấu hình → 1 Load data → 2 EDA → 3 Chuẩn bị dữ liệu → 4 Dataset/DataLoader →
# 5 Model → 6 Loss/Optimizer → 7 Train → 8 Biểu đồ → 9 Đánh giá test →
# 10 Lưu artifact → 11 Tổng kết.
#
# Nguyên tắc: KHÔNG resplit, KHÔNG đổi preprocessing. Mean/std chỉ tính trên train.
# Test chỉ dùng ở Section 9, sau khi đã chọn xong checkpoint bằng validation.

# %% [markdown]
# ## Section 0 — Imports và cấu hình

# %%
import argparse
import json
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import matplotlib

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")  # chạy trên server/CLI không cần màn hình
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


@dataclass
class Config:
    """Toàn bộ siêu tham số. Mặc định = giá trị của notebook train hiện tại."""
    model: str = "gru"              # 'gru' | 'lstm'
    data: str = "data/processed/visign_ready.npz"
    labels: str = ""                # rỗng -> labels.json cạnh file npz
    ckpt_dir: str = "models"
    out_dir: str = "outputs"
    seed: int = 0
    epochs: int = 80
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2
    hidden: int = 128
    layers: int = 2
    dropout: float = 0.3
    label_smoothing: float = 0.1
    patience: int = 15
    grad_clip: float = 1.0
    max_batches: int = 0            # 0 = dùng hết; >0 = giới hạn số batch/epoch (smoke test)
    smoke: bool = False


def parse_config(overrides=None) -> Config:
    p = argparse.ArgumentParser(description="Train GRU/LSTM cho VSL")
    d = Config()
    p.add_argument("--model", choices=["gru", "lstm"], default=d.model)
    p.add_argument("--data", default=d.data)
    p.add_argument("--labels", default=d.labels)
    p.add_argument("--ckpt-dir", dest="ckpt_dir", default=d.ckpt_dir)
    p.add_argument("--out-dir", dest="out_dir", default=d.out_dir)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=d.weight_decay)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--layers", type=int, default=d.layers)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--label-smoothing", dest="label_smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--grad-clip", dest="grad_clip", type=float, default=d.grad_clip)
    p.add_argument("--max-batches", dest="max_batches", type=int, default=d.max_batches)
    p.add_argument("--smoke", action="store_true",
                   help="Chạy nhanh: 2 epoch, 3 batch/epoch, ghi vào thư mục *_smoke (không đụng models/)")
    # parse_known_args: bỏ qua tham số lạ do Jupyter/Kaggle chèn vào
    args, _ = p.parse_known_args([] if IN_NOTEBOOK else None)
    cfg = Config(**vars(args))
    for key, value in (overrides or {}).items():   # dùng trong notebook: OVERRIDES = {"smoke": True}
        assert hasattr(cfg, key), f"Config không có tham số '{key}'"
        setattr(cfg, key, value)
    if cfg.smoke:
        cfg.epochs, cfg.max_batches = 2, 3
        cfg.ckpt_dir, cfg.out_dir = "models_smoke", "outputs_smoke"
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # RNN trên GPU không hoàn toàn deterministic; benchmark=False để giảm dao động giữa các lần chạy.
    torch.backends.cudnn.benchmark = False


# Trong notebook, sửa tại đây thay cho tham số dòng lệnh. Ví dụ: {"smoke": True} hoặc {"model": "lstm", "data": "/kaggle/input/.../visign_ready.npz"}
OVERRIDES = {}
cfg = parse_config(OVERRIDES)
seed_everything(cfg.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = Path(cfg.data)
if not DATA_PATH.is_file() and Path("/kaggle/input").exists():
    # Trên Kaggle tên thư mục input thường khác -> tự tìm
    found = list(Path("/kaggle/input").glob("**/visign_ready.npz"))
    if found:
        DATA_PATH = found[0]
LABELS_PATH = Path(cfg.labels) if cfg.labels else DATA_PATH.parent / "labels.json"
CKPT_DIR, OUT_DIR = Path(cfg.ckpt_dir), Path(cfg.out_dir)
PLOT_DIR = OUT_DIR / "plots"
for d in (CKPT_DIR, OUT_DIR, PLOT_DIR):
    d.mkdir(parents=True, exist_ok=True)
CKPT_PATH = CKPT_DIR / f"{cfg.model}_best.pt"


def finish_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    if IN_NOTEBOOK:
        plt.show()
    plt.close()


print("PyTorch :", torch.__version__)
print("Device  :", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
print("Data    :", DATA_PATH)
print("Labels  :", LABELS_PATH)
print("Ckpt    :", CKPT_PATH)
print("Config  :", json.dumps(asdict(cfg), indent=2))

# %% [markdown]
# ## Section 1 — Load dataset
# Kiểm tra key, shape, dtype, số mẫu/số lớp và split.

# %%
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Không thấy {DATA_PATH}. Dùng --data <đường dẫn> hoặc chạy bước build dataset trước.")
if not LABELS_PATH.is_file():
    raise FileNotFoundError(f"Không thấy {LABELS_PATH}. Dùng --labels <đường dẫn>.")

with np.load(DATA_PATH, allow_pickle=False) as d:
    print("Keys trong npz:", d.files)
    for k in d.files:
        print(f"  {k:8s} shape={d[k].shape} dtype={d[k].dtype}")
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    split = d["split"].astype(str)
    groups = d["group"].astype(str) if "group" in d.files else None

# labels.json được giữ nguyên định dạng gốc (labels_raw) để lưu vào checkpoint,
# còn class_names là list tên lớp theo thứ tự chỉ số, chỉ dùng cho báo cáo.
labels_raw = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
if isinstance(labels_raw, dict):
    items = list(labels_raw.items())
    if all(isinstance(v, int) for _, v in items):      # {tên: chỉ số}
        class_names = [k for k, _ in sorted(items, key=lambda kv: kv[1])]
    else:                                              # {chỉ số: tên}
        class_names = [v for _, v in sorted(items, key=lambda kv: int(kv[0]))]
else:
    class_names = [str(v) for v in labels_raw]
n_classes = len(class_names)

assert X.ndim == 3, f"X cần có shape (N, T, D), nhận {X.shape}"
assert len(X) == len(y) == len(split), "X, y, split lệch số mẫu"
assert y.min() >= 0 and y.max() < n_classes, "Nhãn y nằm ngoài [0, n_classes)"
N, seq_len, in_dim = X.shape
masks = {s: split == s for s in ("train", "val", "test")}
unknown = set(np.unique(split)) - set(masks)
assert not unknown, f"Giá trị split lạ: {unknown}"
assert all(m.any() for m in masks.values()), "Cần có đủ train/val/test"

print(f"\nN={N}  seq_len={seq_len}  in_dim={in_dim}  n_classes={n_classes}")
print("Split:", {s: int(m.sum()) for s, m in masks.items()})

# %% [markdown]
# ## Section 2 — Khám phá dữ liệu
# NaN/Inf, mất cân bằng lớp, frame rỗng (landmark thiếu), thống kê feature.

# %%
assert np.isfinite(X).all(), "X chứa NaN/Inf"
print("NaN/Inf: không có")

counts = {s: np.bincount(y[m], minlength=n_classes) for s, m in masks.items()}
tr = counts["train"]
print(f"Mẫu/lớp (train): min={tr.min()} median={int(np.median(tr))} max={tr.max()} "
      f"imbalance(max/min)={tr.max() / max(tr.min(), 1):.2f}")
for s in ("train", "val", "test"):
    missing = np.where(counts[s] == 0)[0]
    if len(missing):
        print(f"  CẢNH BÁO: {len(missing)} lớp không có mẫu trong {s}: {missing[:10].tolist()}...")

# Frame toàn số 0 thường là frame không detect được landmark (đã được pipeline gán 0).
zero_frames = (np.abs(X).sum(axis=2) == 0)
print(f"Frame rỗng (toàn 0): {zero_frames.mean() * 100:.2f}% tổng số frame; "
      f"mẫu có >50% frame rỗng: {int((zero_frames.mean(1) > 0.5).sum())}")
print(f"Giá trị X: min={X.min():.3f} max={X.max():.3f} mean={X.mean():.3f} std={X.std():.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for s in ("train", "val", "test"):
    ax[0].plot(counts[s], label=s)
ax[0].set(title="Số mẫu theo lớp", xlabel="class id", ylabel="samples")
ax[0].legend()
ax[1].hist(zero_frames.mean(1), bins=30)
ax[1].set(title="Tỉ lệ frame rỗng mỗi mẫu", xlabel="fraction", ylabel="samples")
finish_plot(PLOT_DIR / "eda_overview.png")

# %% [markdown]
# ## Section 3 — Chuẩn bị dữ liệu
# Dùng đúng cột `split` có sẵn. Kiểm tra rò rỉ theo `group`. Mean/std chỉ lấy từ train.

# %%
if groups is None:
    print("CẢNH BÁO: npz không có key 'group' -> không kiểm tra được rò rỉ giữa train/val/test.")
else:
    group_sets = {s: set(groups[m]) for s, m in masks.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = group_sets[a] & group_sets[b]
        assert not overlap, f"Rò rỉ group giữa {a} và {b}: {list(overlap)[:5]}"
    print("Không có group trùng giữa các split: " +
          ", ".join(f"{s}={len(g)} group" for s, g in group_sets.items()))

# Chuẩn hoá theo từng feature, chỉ dùng thống kê của TRAIN.
mean = X[masks["train"]].reshape(-1, in_dim).mean(0).astype(np.float32)
std = X[masks["train"]].reshape(-1, in_dim).std(0).astype(np.float32)
std[std < 1e-6] = 1.0
print(f"mean/std shape = {mean.shape}/{std.shape}; feature hằng số (std<1e-6): {(std == 1.0).sum()}")

data = {s: (X[m], y[m]) for s, m in masks.items()}
for s, (xs, ys) in data.items():
    assert xs.shape[1:] == (seq_len, in_dim) and len(xs) == len(ys)
    print(f"{s:5s}: X={xs.shape} y={ys.shape}")

# %% [markdown]
# ## Section 4 — Dataset và DataLoader
# Augmentation (đổi tốc độ, nhiễu Gauss, dropout frame) **chỉ** áp cho train.

# %%
class SequenceDataset(Dataset):
    def __init__(self, x, y, augment=False):
        self.x = ((x - mean) / std).astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].copy()
        if self.augment:
            T = len(x)
            # 1) time-stretch 0.85x–1.15x bằng nội suy tuyến tính, rồi cắt/đệm về T frame
            L = max(4, int(round(T * np.random.uniform(0.85, 1.15))))
            pos = np.linspace(0, T - 1, L)
            lo = np.floor(pos).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            w = (pos - lo)[:, None]
            x = x[lo] * (1 - w) + x[hi] * w
            if L > T:
                s = np.random.randint(0, L - T + 1)
                x = x[s:s + T]
            elif L < T:
                x = np.concatenate([x, np.repeat(x[-1:], T - L, axis=0)], axis=0)
            # 2) nhiễu Gauss  3) bỏ ngẫu nhiên ~10% frame
            x += np.random.normal(0, 0.05, x.shape).astype(np.float32)
            x *= (np.random.rand(T, 1) > 0.1)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.y[i])


train_ds = SequenceDataset(*data["train"], augment=True)
val_ds = SequenceDataset(*data["val"])
test_ds = SequenceDataset(*data["test"])

train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          drop_last=len(train_ds) > cfg.batch_size, pin_memory=device.type == "cuda")
val_loader = DataLoader(val_ds, batch_size=256, pin_memory=device.type == "cuda")
test_loader = DataLoader(test_ds, batch_size=256, pin_memory=device.type == "cuda")

xb, yb = next(iter(train_loader))
print(f"Batch train: x={tuple(xb.shape)} {xb.dtype}, y={tuple(yb.shape)}, nhãn trong [{yb.min()}, {yb.max()}]")
assert xb.shape[1:] == (seq_len, in_dim) and 0 <= int(yb.min()) and int(yb.max()) < n_classes
assert train_ds.augment and not val_ds.augment and not test_ds.augment
assert torch.equal(val_ds[0][0], val_ds[0][0]), "Val/test phải deterministic (không augment)"
print("Augment: train=True, val=False, test=False")

# %% [markdown]
# ## Section 5 — Model
# Giữ nguyên kiến trúc hiện tại để checkpoint cũ và code inference vẫn tương thích
# (tên tham số: `inp.*`, `gru.*`/`lstm.*`, `head.*`).
#
# ```
# x (B,T,D) → inp: Linear(D,H)+LayerNorm+GELU+Dropout → (B,T,H)
#           → BiRNN(H,H, layers) → (B,T,2H)
#           → concat[mean over T, max over T] → (B,4H)
#           → Dropout + Linear(4H, n_classes) → logits (B,C)
# ```

# %%
class SequenceClassifier(nn.Module):
    def __init__(self, kind, in_dim, n_classes, hidden=128, dropout=0.3, layers=2):
        super().__init__()
        self.kind = kind
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        # setattr để tên tham số trong state_dict là 'lstm.*' hoặc 'gru.*' như bản cũ
        setattr(self, kind, rnn(hidden, hidden, layers, batch_first=True, bidirectional=True,
                                dropout=dropout if layers > 1 else 0.0))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, n_classes))

    def forward(self, x):
        out, _ = getattr(self, self.kind)(self.inp(x))
        return self.head(torch.cat([out.mean(1), out.max(1).values], dim=1))


model = SequenceClassifier(cfg.model, in_dim, n_classes, cfg.hidden, cfg.dropout, cfg.layers).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f"\nTham số huấn luyện: {n_params:,}")
with torch.no_grad():
    model.eval()
    print("Kiểm tra shape:", tuple(xb.shape), "→", tuple(model(xb.to(device)).shape), f"(B, {n_classes})")

# %% [markdown]
# ## Section 6 — Loss, optimizer, scheduler
# - `CrossEntropyLoss(label_smoothing)`: giảm overconfidence khi ~100 lớp, ít mẫu/lớp.
# - `AdamW` + weight decay: regularize nhẹ.
# - `OneCycleLR`: LR tăng đến `lr` rồi giảm dần; cập nhật mỗi **batch** (không phải mỗi epoch).
# - `clip_grad_norm_`: ổn định huấn luyện RNN.

# %%
steps_per_epoch = len(train_loader) if cfg.max_batches <= 0 else min(len(train_loader), cfg.max_batches)
loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)
print(f"steps/epoch={steps_per_epoch}, tổng steps={cfg.epochs * steps_per_epoch}, max_lr={cfg.lr}")

# %% [markdown]
# ## Section 7 — Vòng huấn luyện
# Chọn checkpoint theo **val accuracy** (hoà thì chọn val loss thấp hơn). Test không được dùng ở đây.

# %%
@torch.inference_mode()
def predict(model, loader):
    """Trả về (logits, nhãn thật, loss trung bình) cho một loader."""
    model.eval()
    logits, ys = [], []
    for xb_, yb_ in loader:
        logits.append(model(xb_.to(device)).cpu())
        ys.append(yb_)
    logits, ys = torch.cat(logits), torch.cat(ys)
    return logits.numpy(), ys.numpy(), float(loss_fn(logits, ys))


def make_checkpoint(extra=None):
    """Định dạng checkpoint = bản cũ (các key inference cần) + thêm metadata."""
    ck = {
        "state_dict": model.state_dict(), "model": cfg.model,
        "in_dim": in_dim, "n_classes": n_classes, "hidden": cfg.hidden, "layers": cfg.layers,
        "dropout": cfg.dropout, "mean": mean, "std": std, "labels": labels_raw, "seq_len": int(seq_len),
        "val_acc": best["val_acc"], "epoch": best["epoch"],
        # --- key thêm mới (code cũ bỏ qua được) ---
        "val_f1_macro": best["val_f1"], "val_loss": best["val_loss"],
        "config": asdict(cfg), "bidirectional": True,
    }
    if extra:
        ck.update(extra)
    return ck


if CKPT_PATH.exists():   # không ghi đè checkpoint cũ: sao lưu trước
    backup = CKPT_PATH.with_name(f"{CKPT_PATH.stem}.bak-{time.strftime('%Y%m%d-%H%M%S')}{CKPT_PATH.suffix}")
    shutil.copy2(CKPT_PATH, backup)
    print("Đã sao lưu checkpoint cũ →", backup)

history = {k: [] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr")}
best = {"val_acc": -1.0, "val_loss": float("inf"), "val_f1": 0.0, "epoch": 0}
bad_epochs = 0
t0 = time.time()

for epoch in range(1, cfg.epochs + 1):
    model.train()
    loss_sum, correct, seen = 0.0, 0, 0
    for b, (xb_, yb_) in enumerate(train_loader):
        if cfg.max_batches > 0 and b >= cfg.max_batches:
            break
        xb_, yb_ = xb_.to(device, non_blocking=True), yb_.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb_)
        loss = loss_fn(logits, yb_)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        loss_sum += loss.item() * len(yb_)
        correct += (logits.argmax(1) == yb_).sum().item()
        seen += len(yb_)

    val_logits, val_y, val_loss = predict(model, val_loader)
    val_pred = val_logits.argmax(1)
    val_acc = float(accuracy_score(val_y, val_pred))
    val_f1 = float(f1_score(val_y, val_pred, average="macro", zero_division=0))
    lr_now = optimizer.param_groups[0]["lr"]
    for k, v in zip(history, (epoch, loss_sum / seen, correct / seen, val_loss, val_acc, val_f1, lr_now)):
        history[k].append(v)
    print(f"[{cfg.model}] epoch {epoch:03d}/{cfg.epochs} | train_loss={loss_sum / seen:.4f} "
          f"train_acc={correct / seen:.4f} (đã augment) | val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
          f"val_f1={val_f1:.4f} | lr={lr_now:.2e}")

    if (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"]):
        best = {"val_acc": val_acc, "val_loss": val_loss, "val_f1": val_f1, "epoch": epoch}
        bad_epochs = 0
        torch.save(make_checkpoint(), CKPT_PATH)
    else:
        bad_epochs += 1
        if bad_epochs >= cfg.patience:
            print(f"Early stopping ở epoch {epoch}; tốt nhất = epoch {best['epoch']} (val_acc={best['val_acc']:.4f})")
            break

train_seconds = time.time() - t0
print(f"Hoàn tất huấn luyện sau {train_seconds:.0f}s")

# %% [markdown]
# ## Section 8 — Biểu đồ quá trình huấn luyện

# %%
ep = history["epoch"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(ep, history["train_loss"], label="train (augment)")
ax[0].plot(ep, history["val_loss"], label="val")
ax[0].set(title="Loss", xlabel="epoch")
ax[1].plot(ep, history["train_acc"], label="train (augment)")
ax[1].plot(ep, history["val_acc"], label="val")
ax[1].axvline(best["epoch"], color="gray", ls="--", label="best epoch")
ax[1].set(title="Accuracy", xlabel="epoch")
ax[2].plot(ep, history["lr"])
ax[2].set(title="Learning rate (cuối mỗi epoch)", xlabel="epoch")
for a in ax[:2]:
    a.legend()
    a.grid(alpha=0.3)
ax[2].grid(alpha=0.3)
HISTORY_PLOT = PLOT_DIR / f"{cfg.model}_training_curves.png"
finish_plot(HISTORY_PLOT)
print("Đã lưu:", HISTORY_PLOT)

# %% [markdown]
# ## Section 9 — Đánh giá checkpoint tốt nhất trên test
# Test chỉ được chạm tới ở đây, sau khi đã chọn xong checkpoint.

# %%
saved = torch.load(CKPT_PATH, map_location=device, weights_only=False)
model.load_state_dict(saved["state_dict"])
print(f"Đã nạp checkpoint epoch {saved['epoch']} (val_acc={saved['val_acc']:.4f})")

test_logits, test_y, test_loss = predict(model, test_loader)
test_pred = test_logits.argmax(1)
k = min(5, n_classes)
topk = np.argsort(test_logits, axis=1)[:, -k:]
test_metrics = {
    "test_accuracy": float(accuracy_score(test_y, test_pred)),
    "test_macro_f1": float(f1_score(test_y, test_pred, average="macro", zero_division=0)),
    f"test_top{k}_accuracy": float(np.mean([t in row for t, row in zip(test_y, topk)])),
    "test_loss": test_loss,
    "test_samples": int(len(test_y)),
}
print(json.dumps(test_metrics, indent=2))

report = classification_report(test_y, test_pred, labels=np.arange(n_classes), target_names=class_names,
                               zero_division=0)
print(report)

cm = confusion_matrix(test_y, test_pred, labels=np.arange(n_classes))
cm_off = cm.copy()
np.fill_diagonal(cm_off, 0)
order = np.dstack(np.unravel_index(np.argsort(-cm_off, axis=None), cm_off.shape))[0]
print("Top nhầm lẫn (thật → dự đoán):")
confusions = []
for i, j in order[:15]:
    if cm_off[i, j] == 0:
        break
    confusions.append((class_names[i], class_names[j], int(cm_off[i, j])))
    print(f"  {class_names[i]} → {class_names[j]}: {cm_off[i, j]}")

cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
plt.figure(figsize=(12, 10))
plt.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="tỉ lệ theo hàng")
if n_classes <= 40:
    plt.xticks(range(n_classes), class_names, rotation=90, fontsize=6)
    plt.yticks(range(n_classes), class_names, fontsize=6)
plt.title(f"Confusion matrix (chuẩn hoá) — {cfg.model}")
plt.xlabel("Dự đoán")
plt.ylabel("Thật")
CM_PLOT = PLOT_DIR / f"{cfg.model}_confusion_matrix.png"
finish_plot(CM_PLOT)

# %% [markdown]
# ## Section 10 — Lưu artifact
# Checkpoint giữ nguyên key cũ (`state_dict, model, in_dim, n_classes, hidden, layers, dropout,
# mean, std, labels, seq_len, val_acc, epoch`) + key mới (`config`, `val_f1_macro`, `val_loss`,
# `test_metrics`, `history`). Chọn model đã xong nên ghi thêm test metrics là hợp lệ.

# %%
torch.save(make_checkpoint({"test_metrics": test_metrics, "history": history}), CKPT_PATH)

report_json = {
    "model": cfg.model, "config": asdict(cfg), "n_parameters": n_params,
    "best_epoch": best["epoch"], "best_val_accuracy": best["val_acc"],
    "best_val_macro_f1": best["val_f1"], "best_val_loss": best["val_loss"],
    **test_metrics, "train_seconds": round(train_seconds, 1),
    "top_confusions": [{"true": a, "pred": b, "count": c} for a, b, c in confusions],
}
(OUT_DIR / f"{cfg.model}_report.json").write_text(json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT_DIR / f"{cfg.model}_classification_report.txt").write_text(report, encoding="utf-8")
np.savetxt(OUT_DIR / f"confusion_{cfg.model}.csv", cm, delimiter=",", fmt="%d")
np.savetxt(OUT_DIR / f"{cfg.model}_history.csv",
           np.column_stack([history[k_] for k_ in history]), delimiter=",",
           header=",".join(history), comments="", fmt="%.6g")

# Kiểm tra: nạp lại checkpoint đúng như code inference sẽ làm (chỉ dùng các key cũ)
ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
reload_model = SequenceClassifier(ck["model"], ck["in_dim"], ck["n_classes"], ck["hidden"], ck["dropout"], ck["layers"])
reload_model.load_state_dict(ck["state_dict"])
assert ck["mean"].shape == (in_dim,) and ck["std"].shape == (in_dim,) and ck["seq_len"] == seq_len
print("Checkpoint nạp lại thành công:", CKPT_PATH)

# %% [markdown]
# ## Section 11 — Tổng kết

# %%
print("=" * 60)
print(f"Model            : {cfg.model.upper()} (bidirectional, {n_params:,} tham số)")
print(f"Best epoch       : {best['epoch']}")
print(f"Best val acc     : {best['val_acc']:.4f}")
print(f"Best val macro-F1: {best['val_f1']:.4f}")
for key, v in test_metrics.items():
    print(f"{key:17s}: {v:.4f}" if isinstance(v, float) else f"{key:17s}: {v}")
print(f"Checkpoint       : {CKPT_PATH}")
print(f"Báo cáo          : {OUT_DIR / (cfg.model + '_report.json')}")
print(f"Biểu đồ          : {HISTORY_PLOT}, {CM_PLOT}, {PLOT_DIR / 'eda_overview.png'}")
print("=" * 60)