"""Mô hình chuỗi (PyTorch) cho nhận dạng ký hiệu: GRU hai chiều và 1D-CNN.

Đầu vào (B, T, D): chuỗi đặc trưng đã tiền xử lý + chuẩn hóa z-score theo tập train.
"""
import numpy as np
import torch
import torch.nn as nn

from .preprocess.landmarks import resample


class GRUClassifier(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, n_classes))

    def forward(self, x):
        o, _ = self.gru(self.inp(x))
        return self.head(torch.cat([o.mean(1), o.max(1).values], dim=1))


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM with the same pooled classification head as GRU."""
    def __init__(self, in_dim, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, n_classes))

    def forward(self, x):
        o, _ = self.lstm(self.inp(x))
        return self.head(torch.cat([o.mean(1), o.max(1).values], dim=1))


class CNN1DClassifier(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=128, dropout=0.3):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU(), nn.Dropout(dropout))
        self.net = nn.Sequential(block(in_dim, hidden, 5), block(hidden, hidden, 5), block(hidden, hidden * 2, 3))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, n_classes))

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.max(2).values], dim=1))


def build_model(name, in_dim, n_classes, **kw):
    if name == "gru":
        return GRUClassifier(in_dim, n_classes, **kw)
    if name == "lstm":
        return LSTMClassifier(in_dim, n_classes, **kw)
    if name == "cnn":
        return CNN1DClassifier(in_dim, n_classes, **kw)
    raise ValueError(f"Mô hình không hợp lệ: {name}")


class SeqDataset(torch.utils.data.Dataset):
    """Dataset chuỗi đã chuẩn hóa z-score. augment=True chỉ dùng cho tập train."""

    def __init__(self, X, y, mean, std, augment=False, noise=0.05, speed=(0.85, 1.15), frame_drop=0.1):
        self.X = ((X - mean) / (std + 1e-6)).astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.augment, self.noise, self.speed, self.frame_drop = augment, noise, speed, frame_drop

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            T = len(x)
            L = max(4, int(round(T * np.random.uniform(*self.speed))))  # co giãn tốc độ
            x = resample(x, L)
            if L > T:
                s = np.random.randint(0, L - T + 1)
                x = x[s:s + T]
            elif L < T:
                x = np.concatenate([x, np.repeat(x[-1:], T - L, axis=0)], axis=0)
            x = x + np.random.normal(0, self.noise, x.shape).astype(np.float32)
            x = x * (np.random.rand(T, 1) > self.frame_drop)  # mô phỏng frame mất tay
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), self.y[i]
