"""Demo: mở webcam, vẽ landmark tay/pose/mặt và hiển thị FPS. Nhấn 'q' để thoát."""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr.landmark_extractor import LandmarkExtractor
from slr.visualize import draw_result


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    t0 = time.time()
    prev = t0

    with LandmarkExtractor() as ext:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # selfie view
            ts = int((time.time() - t0) * 1000)
            res = ext.process(frame, ts)
            draw_result(frame, res)

            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(frame, f"L:{bool(res.left_hand)} R:{bool(res.right_hand)} "
                               f"Face:{bool(res.face)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Sign Language CV - Step 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
