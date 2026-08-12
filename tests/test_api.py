from __future__ import annotations

from fastapi.testclient import TestClient

from credit_scoring.app import create_app
from credit_scoring.bundle import save_bundle
from credit_scoring.modeling import train_credit_model


def test_api_predict_and_explain(credit_frame, tmp_path):
    result = train_credit_model(credit_frame, random_state=9)
    artifact = tmp_path / "model.joblib"
    save_bundle(result.bundle, artifact)
    client = TestClient(create_app(artifact))

    assert client.get("/health").json()["ready"] is True
    record = credit_frame.iloc[0].drop(labels=["credit_risk"]).to_dict()
    prediction = client.post("/predict", json={"features": record})
    assert prediction.status_code == 200
    assert 0.0 <= prediction.json()["probability_good"] <= 1.0
    assert "not an automated" in prediction.json()["disclaimer"]

    explanation = client.post("/explain", json={"features": record})
    assert explanation.status_code == 200
    assert len(explanation.json()["contributions"]) == len(result.bundle.feature_names)


def test_api_reports_unavailable_model(tmp_path):
    client = TestClient(create_app(tmp_path / "missing.joblib"))
    response = client.get("/metadata")
    assert response.status_code == 503
