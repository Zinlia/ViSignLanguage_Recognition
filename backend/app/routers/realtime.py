"""WebSocket protocol used by the camera page in frontend/index.html."""
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from slr.landmark_extractor import LandmarkExtractor

router = APIRouter(tags=["realtime"])


@router.websocket("/ws")
async def realtime_camera(websocket: WebSocket):
    await websocket.accept()
    predictors = getattr(websocket.app.state, "predictors", {})
    model_name = websocket.query_params.get("model", "gru").lower()
    predictor = predictors.get(model_name)
    if predictor is None:
        await websocket.send_json({"type": "error", "message": f"Model '{model_name}' is not loaded."})
        await websocket.close(code=1008)
        return

    flip = websocket.query_params.get("flip", "0").lower() in {"1", "true", "yes"}
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsl-camera")
    loop = asyncio.get_running_loop()
    extractor = None
    frames = []
    mode = "record"
    started_at = 0.0
    try:
        requested_fps = float(websocket.query_params.get("fps", "15"))
    except ValueError:
        requested_fps = 15.0
    fps_estimate = max(1.0, min(requested_fps, 60.0))
    frame_count = 0
    predict_stride = max(1, round(fps_estimate))
    try:
        extractor = await loop.run_in_executor(executor, lambda: LandmarkExtractor(image_mode=True))
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                encoded = np.frombuffer(message["bytes"], dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    await websocket.send_json({"type": "error", "message": "Không giải mã được frame camera."})
                    continue
                if flip:
                    frame = cv2.flip(frame, 1)
                result = await loop.run_in_executor(executor, extractor.process, frame)
                frame_count += 1
                if started_at:
                    elapsed = max(time.perf_counter() - started_at, 1e-3)
                    fps_estimate = frame_count / elapsed
                if mode in {"record", "live"}:
                    features = await loop.run_in_executor(executor, extractor.to_feature_vector, result)
                    frames.append(features)
                    if mode == "live" and len(frames) > 3 * predictor.seq_len:
                        frames = frames[-3 * predictor.seq_len:]

                await websocket.send_json({
                    "type": "frame", "n": frame_count,
                    "left": bool(result.left_hand), "right": bool(result.right_hand),
                })

                # Experimental continuous mode: infer from a rolling clip, at most once/second.
                if mode == "live" and frame_count >= predictor.seq_len and frame_count % predict_stride == 0:
                    window = np.asarray(frames[-2 * predictor.seq_len:], dtype=np.float32)
                    try:
                        prediction = await loop.run_in_executor(
                            executor, predictor.predict_raw, window, websocket.app.state.top_k
                        )
                        prediction.update(type="prediction", fps=round(fps_estimate, 2))
                    except ValueError as exc:
                        prediction = {"type": "prediction", "ok": False, "error": str(exc)}
                    await websocket.send_json(prediction)
                continue

            text = message.get("text")
            if text is None:
                continue
            try:
                command = json.loads(text).get("cmd")
            except (json.JSONDecodeError, AttributeError):
                await websocket.send_json({"type": "error", "message": "Lệnh WebSocket không hợp lệ."})
                continue

            if command in {"start", "live"}:
                mode = "live" if command == "live" else "record"
                frames = []
                frame_count = 0
                started_at = time.perf_counter()
                fps_estimate = max(1.0, min(requested_fps, 60.0))
            elif command == "stop":
                elapsed = max(time.perf_counter() - started_at, 1e-3)
                try:
                    report = await loop.run_in_executor(
                        executor,
                        predictor.predict_raw,
                        np.asarray(frames, dtype=np.float32),
                        websocket.app.state.top_k,
                    )
                    report.update(
                        type="result", duration_s=round(elapsed, 2),
                        fps=round(frame_count / elapsed, 2), auto_stopped=False,
                    )
                except ValueError as exc:
                    report = {"type": "result", "ok": False, "error": str(exc)}
                await websocket.send_json(report)
                frames = []
                started_at = 0.0
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        if extractor is not None:
            await loop.run_in_executor(executor, extractor.close)
        executor.shutdown(wait=False)
