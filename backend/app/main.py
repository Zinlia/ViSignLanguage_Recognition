"""FastAPI application for VSL practice and video-based prediction."""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add the repository's src/ before importing app services: predictor imports slr.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Request

from app.core.config import GRU_MODEL_PATH, LSTM_MODEL_PATH, MAX_UPLOAD_BYTES, ROOT, TOP_K
from app.routers.predict import router as predict_router
from app.routers.realtime import router as realtime_router
from app.schemas.prediction import HealthResponse
from app.services.predictor import VSLPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictors = {}
    for name, path in (("gru", GRU_MODEL_PATH), ("lstm", LSTM_MODEL_PATH)):
        if path.is_file():
            predictors[name] = VSLPredictor(path, expected_model=name)
    if not predictors:
        raise FileNotFoundError(
            f"No GRU/LSTM checkpoint found. Expected {GRU_MODEL_PATH} or {LSTM_MODEL_PATH}."
        )
    app.state.predictors = predictors
    app.state.predictor = predictors.get("gru") or next(iter(predictors.values()))
    app.state.max_upload_bytes = MAX_UPLOAD_BYTES
    app.state.top_k = TOP_K
    yield


app = FastAPI(title="VSL Practice API", version="1.0.0", lifespan=lifespan)
app.include_router(predict_router)
app.include_router(realtime_router)


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok" if predictor else "starting", model_loaded=predictor is not None,
        device=str(predictor.device) if predictor else None,
        model=predictor.name if predictor else None,
        classes=len(predictor.labels) if predictor else 0,
        models=sorted(getattr(request.app.state, "predictors", {}).keys()),
    )


@app.get("/api/models", tags=["health"])
async def available_models(request: Request):
    predictors = getattr(request.app.state, "predictors", {})
    names = [name for name in ("gru", "lstm") if name in predictors]
    sample = next(iter(predictors.values()), None)
    return {
        "models": names,
        "default": "gru" if "gru" in predictors else (names[0] if names else None),
        "device": str(sample.device) if sample else None,
        "models_dir": str(ROOT / "models"),
    }


@app.get("/api/model/{model_name}", tags=["health"])
async def model_info(model_name: str, request: Request):
    predictor = getattr(request.app.state, "predictors", {}).get(model_name.lower())
    if predictor is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' is not loaded.")
    return predictor.metadata()
