"""REST API that serves the trained model.

Run locally:  uvicorn src.api:app --reload
Docs page:    http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from . import config
from .predict import load_artifacts


class OrderInput(BaseModel):
    """Pydantic checks every request automatically: wrong types or impossible
    values are rejected with a clear 422 error before they reach the model."""
    delivery_days: float = Field(ge=0, le=365)
    days_vs_estimate: float = Field(ge=-365, le=365)
    total_price: float = Field(ge=0)
    total_freight: float = Field(ge=0)
    num_items: int = Field(ge=1, le=100)
    payment_installments: float = Field(default=1, ge=0, le=60)
    product_category: str = "unknown"


def create_app(model_dir=None) -> FastAPI:
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", config.ARTIFACTS_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model ONCE at startup, not on every request.
        app.state.model, app.state.metadata = load_artifacts(model_dir)
        yield

    app = FastAPI(title="Bad Review Prediction API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model": request.app.state.metadata["model_name"]}

    @app.get("/model-info")
    def model_info(request: Request):
        meta = request.app.state.metadata
        return {k: meta[k] for k in ("model_name", "threshold", "trained_at", "test_metrics", "base_rate")}

    @app.post("/predict")
    def predict(order: OrderInput, request: Request):
        meta = request.app.state.metadata
        row = {col: getattr(order, col) for col in config.NUMERIC_FEATURES}
        row[config.CATEGORICAL_FEATURES[0]] = order.product_category
        frame = pd.DataFrame([row], columns=config.ALL_FEATURES)
        probability = float(request.app.state.model.predict_proba(frame)[0, 1])
        return {
            "bad_review_probability": round(probability, 4),
            "flagged": probability >= meta["threshold"],
            "threshold": meta["threshold"],
            "model": meta["model_name"],
        }

    return app


app = create_app()
