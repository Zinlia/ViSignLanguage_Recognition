# Nhận diện ngôn ngữ ký hiệu

Pipeline chính dùng chung một bộ dữ liệu, tiền xử lý, định dạng checkpoint và demo suy luận cho hai mô hình LSTM và GRU. Dataset nguồn là ViSignLanguage-Video trên Hugging Face.

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/00_download_models.py
```

## Pipeline từ dữ liệu đến camera

### 1. Trích landmark

```powershell
python scripts/03_extract_hf_dataset.py --list-only
python scripts/03_extract_hf_dataset.py --splits train
```

Script tải/giải nén dữ liệu nguồn nếu cần và trích các video có nhãn trong split `train` thành mảng landmark `(T, 277)`. `--list-only` xem số video theo split trước khi trích; `--limit 50` chạy thử trên tối đa 50 video. Private test của nguồn thường không có nhãn và chỉ dành cho dự đoán, không dùng để tính điểm.

Kết quả nằm trong `data/processed/visign/` cùng `manifest.csv`. Nếu đã trích landmark và chỉ muốn cập nhật dataset, không cần chạy bước này lần nữa.

### 2. Tiền xử lý và chia train/validation/test

```powershell
python scripts/04_build_dataset.py
```

Mặc định chỉ lấy split có nhãn `train`, loại mẫu không đạt ngưỡng phát hiện landmark, chuyển mỗi clip thành chuỗi 30 frame và chia theo group để các bản biến thể cùng video không rơi vào các tập khác nhau. Kết quả:

- `data/processed/visign_ready.npz`: đặc trưng `X`, nhãn số `y`, `split`, `group` và đường dẫn mẫu.
- `data/processed/labels.json`: thứ tự nhãn tương ứng với `y`.
- `data/processed/build_report.json`: số mẫu, phân bố lớp và thống kê split/loại mẫu.

Tỷ lệ mặc định là 70% train, 15% validation, 15% test. Validation dùng để chọn checkpoint; test chỉ dùng báo cáo cuối. Kiểm tra `build_report.json` sau khi build để biết số mẫu thực tế và lớp nào thiếu dữ liệu.

### 3. Huấn luyện và so sánh LSTM/GRU

Train cả hai mô hình trong một lần chạy trên cùng `visign_ready.npz`, split và cấu hình:

```powershell
python scripts/07_train_sequence.py --model both --device cuda
```

`both` chạy LSTM và GRU lần lượt, đặt lại cùng seed trước mỗi model, rồi lưu bảng so sánh ở `outputs/model_comparison.json` và `.csv`. Cả hai dùng cùng preprocessing, phép chuẩn hóa chỉ fit trên train và cùng các split. Có thể train riêng hoặc đặt thông số giống nhau rõ ràng:

```powershell
python scripts/07_train_sequence.py --model both --seed 0 --epochs 80 --device cuda
```

Mỗi lần train lưu checkpoint tốt nhất theo validation tại `models/lstm_best.pt` hoặc `models/gru_best.pt`. Checkpoint bao gồm kiến trúc, nhãn, mean/std và cấu hình train để suy luận. Báo cáo metric, classification report, confusion matrix và biểu đồ loss/accuracy/learning rate nằm trong `outputs/`.

Chạy smoke test nhanh trên một batch, không ghi đè checkpoint/báo cáo chính:

```powershell
python scripts/07_train_sequence.py --model both --epochs 1 --max-train-batches 1 --batch 8 --patience 1 --no-augment --device cpu --checkpoint-dir models/smoke --output-dir outputs/smoke
```

`scripts/10_train_lstm.py` vẫn được giữ làm lệnh tương thích; lệnh mới nên dùng trainer chung ở trên.

### 4. Thử bằng camera hoặc video

```powershell
python scripts/11_webcam_demo.py --ckpt models/lstm_best.pt
python scripts/11_webcam_demo.py --ckpt models/gru_best.pt
```

Mặc định demo tự bắt đầu ghi khi MediaPipe phát hiện tay, rồi dự đoán sau khi tay ra khỏi khung hình liên tục 12 frame. Có thể dùng `--release-frames` để đổi ngưỡng kết thúc, `--duration` để đặt giới hạn thời lượng, hoặc `--trigger space` để ghi thủ công bằng SPACE. `Q` thoát; `--camera 1` chọn camera khác. Để thử một clip đã quay:

```powershell
python scripts/11_webcam_demo.py --ckpt models/gru_best.pt --video "D:\videos\ky_hieu.mp4"
```

Mỗi clip/video đầu vào được xem là một ký hiệu. Demo dùng chung bước tiền xử lý landmark và chuẩn hóa đã lưu trong checkpoint. Kết quả chẩn đoán được lưu trong `outputs/predictions/`.

## Cấu hình thường dùng

Trainer hỗ trợ `--epochs`, `--batch`, `--lr`, `--hidden`, `--dropout`, `--patience`, `--seed`, `--device` và `--no-augment`. Ví dụ:

```powershell
python scripts/07_train_sequence.py --model lstm --epochs 100 --batch 64 --seed 0
```

`01_webcam_demo.py` và `02_record_samples.py` là các tiện ích bổ trợ; pipeline train và suy luận chính dùng các script ở trên.

## Ứng dụng web nhận diện ký hiệu

Ứng dụng dùng một trang HTML/JavaScript tại `frontend/index.html`. Trang hỗ trợ camera qua WebSocket và tải video để dự đoán. Backend phát hiện tay bằng `LandmarkExtractor(image_mode=True)` và suy luận bằng cùng preprocessing/checkpoint như pipeline train. Confidence là xác suất phân loại, không đánh giá chất lượng kỹ thuật ký hiệu. Cần có ba model MediaPipe `.task` trong `models/` (tải bằng `python scripts/00_download_models.py`).

### Chạy backend

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Nếu virtual environment nằm ngoài repo, dùng `python -m pip` và `python -m uvicorn` từ environment đã cài dependencies. Mặc định API tìm `models/gru_best.pt` và `models/lstm_best.pt`; các đường dẫn có thể đổi qua `VSL_GRU_MODEL_PATH` và `VSL_LSTM_MODEL_PATH` trong `backend/.env` (xem `.env.example`).

Swagger UI: `http://localhost:8000/docs`. API gồm `GET /api/health`, `GET /api/models`, `GET /api/model/{key}`, `POST /api/predict/video` và WebSocket `/ws`. Upload clip mặc định tối đa 50 MB; giới hạn cấu hình bằng `VSL_MAX_UPLOAD_MB`.

### Chạy frontend

Mở terminal thứ hai:

```powershell
cd frontend
npm install
npm run dev
```

Mở `http://localhost:5173`, chọn model rồi nhấn **Bắt đầu**. Có thể chọn ghi một đoạn để dự đoán hoặc thử chế độ liên tục trên cửa sổ trượt. Tab video cho phép tải clip lên để phân loại. Vite chuyển tiếp API và WebSocket tới `localhost:8000`.
# ViSignLanguage-Detection
