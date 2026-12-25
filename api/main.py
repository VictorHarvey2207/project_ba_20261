"""Run with: uvicorn api.main:app --port 8000"""
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from api.schemas import PredictionResponse, PropertyRequest
from api.service import ROOT, ValuationService

logger = logging.getLogger("valuation")


def log_path():
    return Path(os.getenv("PREDICTION_LOG", ROOT / "data/monitoring/prediction_logs.jsonl"))


def append_line(path, record):
    """Append one JSON line for monitoring. A failed write must not fail the request."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(record) + "\n")
    except OSError:
        logger.exception("Could not write monitoring log %s", path)


@asynccontextmanager
async def lifespan(app):
    app.state.service = ValuationService()
    yield


app = FastAPI(title="Ames House Price API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def count_invalid(request, error):
    """Record only the time of a rejected request, never its content."""
    append_line(log_path().with_name("invalid_requests.jsonl"),
                {"timestamp_utc": datetime.now(timezone.utc).isoformat()})
    return await request_validation_exception_handler(request, error)


@app.get("/health")
def health(request: Request):
    service = request.app.state.service
    return {"status": "ok", "model_version": service.meta["model_version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict_price(payload: PropertyRequest, request: Request):
    result = request.app.state.service.predict(payload)
    append_line(log_path(), result)
    # Free hosting erases local files, so the same record also goes to the service log.
    print("PREDICTION_LOG " + json.dumps(result), flush=True)
    return result
