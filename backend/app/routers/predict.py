import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/api", tags=["prediction"])
ALLOWED_SUFFIXES = {".mp4", ".mov", ".webm", ".avi", ".mkv"}


@router.post("/predict/video", tags=["prediction"])
async def predict_video(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("gru"),
    flip: str = Form("false"),
):
    """Video-upload endpoint used by the current standalone frontend HTML."""
    predictor = request.app.state.predictors.get(model.lower())
    if predictor is None:
        raise HTTPException(status_code=422, detail=f"Model '{model}' is not loaded.")
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Upload MP4, MOV, WebM, AVI, or MKV video.")

    temp_path = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(prefix="vsl-", suffix=suffix, delete=False) as temp:
            temp_path = Path(temp.name)
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > request.app.state.max_upload_bytes:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit.")
                temp.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        return await run_in_threadpool(
            predictor.predict_video_report, temp_path, request.app.state.top_k,
            flip.strip().lower() in {"1", "true", "yes", "on"},
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Video inference failed.") from exc
    finally:
        await file.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
