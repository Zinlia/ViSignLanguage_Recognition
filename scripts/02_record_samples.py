"""Quay mẫu và lưu chuỗi landmark thành file .npy.

Dùng:  python scripts/02_record_samples.py --label xin_chao --person p01
Phím:  SPACE = bắt đầu/dừng quay một mẫu,  q = thoát.
Kết quả: data/raw/<label>/<person>_<số thứ tự>.npy  với shape (T, 277)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr.config import DATA_RAW
from slr.landmark_extractor import LandmarkExtractor
from slr.visualize import draw_result


def next_index(folder: Path, person: str) -> int:
    return len(list(folder.glob(f"{person}_*.npy")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="tên ký hiệu, vd: xin_chao")
    ap.add_argument("--person", required=True, help="mã người quay, vd: p01")
    args = ap.parse_args()

    out_dir = DATA_RAW / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    recording, buffer = False, []
    t0 = time.time()

    with LandmarkExtractor() as ext:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            ts = int((time.time() - t0) * 1000)
            res = ext.process(frame, ts)
            draw_result(frame, res)

            if recording:
                buffer.append(ext.to_feature_vector(res))
                cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(frame, f"REC {len(buffer)}", (50, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            n = next_index(out_dir, args.person)
            cv2.putText(frame, f"{args.label} | {args.person} | saved: {n}",
                        (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            cv2.imshow("Record", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if not recording:
                    recording, buffer = True, []
                else:
                    recording = False
                    if len(buffer) >= 10:
                        arr = np.stack(buffer).astype(np.float32)
                        path = out_dir / f"{args.person}_{n:03d}.npy"
                        np.save(path, arr)
                        print(f"Đã lưu {path} shape={arr.shape}")
                    else:
                        print("Mẫu quá ngắn, bỏ qua.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
