from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .bundle import ModelBundle, load_bundle
from .explain import local_contrastive_explanation


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="Feature record matching the documented project schema.",
    )


class PredictionResponse(BaseModel):
    probability_good: float
    decision: str
    threshold: float
    disclaimer: str


def create_app(model_path: str | Path | None = None) -> FastAPI:
    artifact_path = Path(model_path or os.getenv("CREDIT_MODEL_PATH", "artifacts/model/model_bundle.joblib"))
    app = FastAPI(
        title="Credit Scoring XAI API",
        version="0.1.0",
        description=(
            "Educational credit-risk benchmark API. Outputs are model scores and explanations, "
            "not automated credit decisions."
        ),
    )

    def bundle() -> ModelBundle:
        if not artifact_path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model artifact is not available at {artifact_path}. "
                    "Train the model before serving the API."
                ),
            )
        return load_bundle(artifact_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        available = artifact_path.exists()
        return {
            "status": "ok" if available else "model_unavailable",
            "model_path": str(artifact_path),
            "ready": available,
        }

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        model = bundle()
        return {
            "model_name": model.model_name,
            "threshold": model.threshold,
            "required_features": model.feature_names,
            "training_metadata": model.metadata,
            "disclaimer": "For educational/research use only; do not use as an automated lending decision.",
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        model = bundle()
        try:
            prediction = model.predict(pd.DataFrame([request.features])).iloc[0]
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PredictionResponse(
            probability_good=float(prediction["probability_good"]),
            decision=str(prediction["decision"]),
            threshold=float(prediction["threshold"]),
            disclaimer=(
                "Model output is not an automated approval/denial and requires qualified human review."
            ),
        )

    @app.post("/explain")
    def explain(request: PredictionRequest) -> dict[str, Any]:
        model = bundle()
        try:
            return local_contrastive_explanation(model, request.features)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()


def main() -> None:
    uvicorn.run("credit_scoring.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
