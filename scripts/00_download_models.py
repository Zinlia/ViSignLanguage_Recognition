"""Tải 3 file model .task của MediaPipe vào thư mục models/."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr.config import MODEL_DIR, MODEL_URLS

MODEL_DIR.mkdir(exist_ok=True)
for name, url in MODEL_URLS.items():
    dst = MODEL_DIR / name
    if dst.exists():
        print(f"[skip] {name} đã có")
        continue
    print(f"[download] {name} ...")
    urllib.request.urlretrieve(url, dst)
print("Xong.")
