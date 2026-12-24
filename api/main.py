"""Run with: uvicorn api.main:app --port 8000"""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

from api.schemas import PredictionResponse, PropertyRequest
from api.service import ROOT, ValuationService

logger = logging.getLogger("valuation")


def log_prediction(record):
    """Append one JSON line for monitoring. A failed write must not fail the request."""
    path = Path(os.getenv("PREDICTION_LOG", ROOT / "data/monitoring/prediction_logs.jsonl"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(record) + "\n")
    except OSError:
        logger.exception("Could not write prediction log %s", path)


@asynccontextmanager
async def lifespan(app):
    app.state.service = ValuationService()
    yield


app = FastAPI(title="Ames House Price API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    service = request.app.state.service
    return {"status": "ok", "model_version": service.meta["model_version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict_price(payload: PropertyRequest, request: Request):
    result = request.app.state.service.predict(payload)
    log_prediction(result)
    return result
