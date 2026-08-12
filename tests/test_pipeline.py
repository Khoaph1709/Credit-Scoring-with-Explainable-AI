from __future__ import annotations

import pytest

from credit_scoring.bundle import load_bundle, save_bundle
from credit_scoring.data import validate_dataframe
from credit_scoring.explain import global_permutation_importance, local_contrastive_explanation
from credit_scoring.modeling import train_credit_model
from credit_scoring.schema import TARGET_COLUMN


def test_training_bundle_round_trip_and_explanations(credit_frame, tmp_path):
    result = train_credit_model(credit_frame, random_state=11)
    assert result.bundle.model_name in {"logistic_regression", "random_forest"}
    assert 0.0 <= result.bundle.threshold <= 1.0
    assert 0.0 <= result.test_metrics.roc_auc <= 1.0

    path = tmp_path / "bundle.joblib"
    save_bundle(result.bundle, path)
    loaded = load_bundle(path)
    prediction = loaded.predict(credit_frame.iloc[:2])
    assert list(prediction.columns) == ["probability_good", "decision", "threshold"]
    assert prediction["decision"].isin(["good", "bad"]).all()

    explanation = local_contrastive_explanation(loaded, credit_frame.iloc[0].to_dict())
    assert len(explanation["contributions"]) == len(loaded.feature_names)
    importance = global_permutation_importance(
        loaded, result.test_features, result.test_target, repeats=2, random_state=11
    )
    assert len(importance) == len(loaded.feature_names)


def test_schema_validation_rejects_missing_feature(credit_frame):
    malformed = credit_frame.drop(columns=["age"])
    with pytest.raises(ValueError, match="age"):
        validate_dataframe(malformed, require_target=True)


def test_training_rejects_single_class(credit_frame):
    one_class = credit_frame.copy()
    one_class[TARGET_COLUMN] = "good"
    with pytest.raises(ValueError, match="both good and bad"):
        train_credit_model(one_class)
