# ViSignLanguage-Detection

Nhận diện ngôn ngữ ký hiệu Việt Nam (VSL) từ video bằng landmark MediaPipe và mạng hồi quy **LSTM** / **GRU**. Dự án gồm pipeline xử lý dữ liệu, huấn luyện và so sánh hai mô hình, demo camera, và ứng dụng web (backend FastAPI + frontend) để thử nghiệm realtime hoặc tải video lên.

- **Dữ liệu:** [ViSignLanguage-Video](https://huggingface.co/datasets) (Hugging Face), khoảng 100 lớp ký hiệu.
- **Đầu vào mô hình:** chuỗi 30 frame × 328 đặc trưng landmark (tay, dáng người) đã chuẩn hoá.
- **Công bằng khi so sánh:** LSTM và GRU dùng chung dữ liệu, tiền xử lý, split theo group, seed, cấu hình và tiêu chí chọn checkpoint.

## Pipeline

```
Video ─► Trích landmark ─► Tiền xử lý (30 frame) ─► Chia train/val/test theo group
                                                         │
Camera / Video ─► Landmark ─► Tiền xử lý ─► LSTM | GRU ◄─┘ (train, chọn checkpoint theo validation)
```

## Cấu trúc thư mục

```
├── scripts/            # Các bước pipeline (00 → 11)
├── src/slr/            # Trích landmark, tiền xử lý, mô hình, suy luận
├── backend/            # API FastAPI (app/main.py)
├── frontend/           # Giao diện web
├── data/processed/     # Landmark, visign_ready.npz, labels.json, build_report.json
├── models/             # Checkpoint (*.pt) và model MediaPipe (*.task)
└── outputs/            # Báo cáo, biểu đồ, kết quả dự đoán
```

## Cài đặt

Yêu cầu Python 3.10+ (và Node.js nếu chạy frontend).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_download_models.py   # tải model MediaPipe (.task) vào models/
```

## Sử dụng

### 1. Trích landmark

```powershell
python scripts/03_extract_hf_dataset.py --list-only   # xem số video theo split
python scripts/03_extract_hf_dataset.py --splits train
```

Tải và giải nén dữ liệu nguồn nếu cần, rồi trích mỗi video có nhãn thành mảng landmark `(T, 277)` trong `data/processed/visign/` cùng `manifest.csv`. Dùng `--limit 50` để chạy thử. Split private test của nguồn không có nhãn nên không dùng để tính điểm. Bỏ qua bước này nếu đã trích xong.

### 2. Tiền xử lý và chia dữ liệu

```powershell
python scripts/04_build_dataset.py
```

Chỉ lấy split `train` có nhãn, loại mẫu không đạt ngưỡng phát hiện landmark, chuyển mỗi clip thành chuỗi 30 frame và chia **70% train / 15% validation / 15% test theo group** để các biến thể của cùng một video không rơi vào các tập khác nhau.

| File | Nội dung |
|---|---|
| `data/processed/visign_ready.npz` | `X`, `y`, `split`, `group`, đường dẫn mẫu |
| `data/processed/labels.json` | Thứ tự nhãn tương ứng với `y` |
| `data/processed/build_report.json` | Số mẫu, phân bố lớp, thống kê split và mẫu bị loại |

Hãy xem `build_report.json` để biết số mẫu thực tế và các lớp thiếu dữ liệu.

### 3. Huấn luyện và so sánh LSTM / GRU

```powershell
python scripts/07_train_sequence.py --model both --device cuda
```

`both` huấn luyện LSTM rồi GRU, đặt lại cùng seed trước mỗi model và lưu bảng so sánh vào `outputs/model_comparison.json` / `.csv`. Mean/std chuẩn hoá chỉ fit trên train. Validation dùng để chọn checkpoint; **test chỉ dùng cho báo cáo cuối**.

**Kết quả đầu ra**

- `models/lstm_best.pt`, `models/gru_best.pt`: checkpoint tốt nhất theo validation, chứa kiến trúc, nhãn, mean/std và cấu hình train để suy luận.
- `outputs/`: metric, classification report, confusion matrix, biểu đồ loss / accuracy / learning rate.

**Tuỳ chọn thường dùng**

| Tham số | Ý nghĩa |
|---|---|
| `--model {lstm,gru,both}` | Chọn mô hình huấn luyện |
| `--epochs`, `--batch`, `--lr` | Số epoch, batch size, learning rate |
| `--hidden`, `--dropout` | Kích thước ẩn, dropout |
| `--patience` | Early stopping |
| `--seed` | Seed ngẫu nhiên |
| `--device {cuda,cpu}` | Thiết bị |
| `--no-augment` | Tắt augmentation |

```powershell
python scripts/07_train_sequence.py --model lstm --epochs 100 --batch 64 --seed 0
```

**Smoke test** (một batch, không ghi đè checkpoint/báo cáo chính):

```powershell
python scripts/07_train_sequence.py --model both --epochs 1 --max-train-batches 1 --batch 8 --patience 1 --no-augment --device cpu --checkpoint-dir models/smoke --output-dir outputs/smoke
```

> `scripts/10_train_lstm.py` được giữ để tương thích; lệnh mới nên dùng `07_train_sequence.py`.

### 4. Demo camera / video

```powershell
python scripts/11_webcam_demo.py --ckpt models/gru_best.pt
python scripts/11_webcam_demo.py --ckpt models/lstm_best.pt
python scripts/11_webcam_demo.py --ckpt models/gru_best.pt --video "D:\videos\ky_hieu.mp4"
```

Mặc định demo tự ghi khi MediaPipe phát hiện tay và dự đoán sau khi tay rời khung hình liên tục 12 frame. Mỗi clip/video được xem là **một ký hiệu**; tiền xử lý và chuẩn hoá giống hệt lúc train. Kết quả chẩn đoán lưu ở `outputs/predictions/`.

| Tham số | Ý nghĩa |
|---|---|
| `--release-frames` | Số frame không thấy tay để kết thúc ghi |
| `--duration` | Giới hạn thời lượng ghi |
| `--trigger space` | Ghi thủ công bằng phím SPACE |
| `--camera N` | Chọn camera khác |
| `Q` | Thoát |

## Ứng dụng web

Camera qua WebSocket hoặc tải video lên để dự đoán. Backend dùng `LandmarkExtractor(image_mode=True)` và cùng tiền xử lý/checkpoint như pipeline train. Cần ba model MediaPipe `.task` trong `models/` (bước cài đặt đã tải).

> Confidence là xác suất phân loại của mô hình, không đánh giá chất lượng kỹ thuật của ký hiệu.

### Backend

```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Tài liệu API (Swagger UI): http://localhost:8000/docs

| Endpoint | Chức năng |
|---|---|
| `GET /api/health` | Kiểm tra trạng thái dịch vụ |
| `GET /api/models` | Danh sách model khả dụng |
| `GET /api/model/{key}` | Thông tin chi tiết một model |
| `POST /api/predict/video` | Tải clip lên và nhận dự đoán |
| `WS /ws` | Nhận diện từ camera theo thời gian thực |

**Cấu hình** (đặt trong `backend/.env`, xem `.env.example`):

| Biến | Mặc định / Ý nghĩa |
|---|---|
| `VSL_GRU_MODEL_PATH` | Mặc định `models/gru_best.pt` |
| `VSL_LSTM_MODEL_PATH` | Mặc định `models/lstm_best.pt` |
| `VSL_MAX_UPLOAD_MB` | Dung lượng upload tối đa, mặc định 50 |

### Frontend

Mở terminal thứ hai:

```powershell
cd frontend
npm install
npm run dev
```

Mở http://localhost:5173, chọn model rồi nhấn **Bắt đầu**. Hai chế độ camera: ghi một đoạn rồi dự đoán, hoặc liên tục trên cửa sổ trượt. Tab video cho phép tải clip lên. Vite chuyển tiếp API và WebSocket tới `localhost:8000`.

> Trình duyệt chỉ cho phép camera trên `localhost` hoặc HTTPS.

## Lưu ý

- Mọi so sánh LSTM/GRU nên dùng cùng split và seed; để kết luận chắc chắn, lặp lại với nhiều seed vì tập test nhỏ và nhiều lớp chỉ có vài mẫu.
- Checkpoint phải khớp phiên bản tiền xử lý đã dùng để build dataset; nếu đổi tiền xử lý, hãy build lại dataset và train lại.
- `01_webcam_demo.py` và `02_record_samples.py` chỉ là tiện ích bổ trợ.

## Ghi nhận

Dữ liệu: ViSignLanguage-Video (Hugging Face). Trích landmark: [MediaPipe](https://developers.google.com/mediapipe).