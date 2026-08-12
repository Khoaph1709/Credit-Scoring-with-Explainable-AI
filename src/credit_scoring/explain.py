from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .bundle import ModelBundle
from .schema import NUMERIC_FEATURES


def global_permutation_importance(
    bundle: ModelBundle,
    features: pd.DataFrame,
    target: pd.Series,
    repeats: int = 20,
    random_state: int = 42,
) -> list[dict[str, float | str]]:
    """Estimate model reliance on original input features using ROC-AUC permutation.

    Values measure predictive reliance, not causality, fairness, or applicant
    suitability. Compute this on held-out data whenever practical.
    """
    y_good = (target.astype(str) == "good").to_numpy()
    result = permutation_importance(
        bundle.pipeline,
        features[bundle.feature_names],
        y_good,
        scoring="roc_auc",
        n_repeats=repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    entries = [
        {
            "feature": name,
            "importance_mean": float(mean),
            "importance_std": float(std),
        }
        for name, mean, std in zip(
            bundle.feature_names,
            result.importances_mean,
            result.importances_std,
            strict=True,
        )
    ]
    return sorted(entries, key=lambda item: float(item["importance_mean"]), reverse=True)


def local_contrastive_explanation(bundle: ModelBundle, record: dict[str, Any]) -> dict[str, Any]:
    """Explain a score by replacing one feature at a time with a reference profile.

    This is a model-behavior explanation. It is local and associative: it must
    not be interpreted as a causal explanation or a recommendation to alter an
    applicant's protected or sensitive attribute.
    """
    row = _record_frame(bundle, record)
    probability = float(bundle.predict_probability_good(row)[0])
    reference = _record_frame(bundle, bundle.reference_profile)
    reference_probability = float(bundle.predict_probability_good(reference)[0])
    contributions = []
    for feature in bundle.feature_names:
        counterfactual = row.copy()
        if feature in NUMERIC_FEATURES:
            counterfactual[feature] = counterfactual[feature].astype(float)
        counterfactual.loc[counterfactual.index[0], feature] = bundle.reference_profile[feature]
        probability_without_feature = float(bundle.predict_probability_good(counterfactual)[0])
        contributions.append(
            {
                "feature": feature,
                "value": _json_value(row.iloc[0][feature]),
                "reference_value": _json_value(bundle.reference_profile[feature]),
                "contribution_to_probability_good": probability - probability_without_feature,
            }
        )
    contributions.sort(key=lambda item: abs(float(item["contribution_to_probability_good"])), reverse=True)
    return {
        "probability_good": probability,
        "decision": "good" if probability >= bundle.threshold else "bad",
        "threshold": bundle.threshold,
        "reference_probability_good": reference_probability,
        "method": "one_feature_at_a_time_reference_replacement",
        "caveat": "Associative local model explanation; not causal and not an automated lending decision.",
        "contributions": contributions,
    }


def _record_frame(bundle: ModelBundle, record: dict[str, Any]) -> pd.DataFrame:
    missing = sorted(set(bundle.feature_names).difference(record))
    if missing:
        raise ValueError(f"Record is missing required features: {', '.join(missing)}")
    return pd.DataFrame([{feature: record[feature] for feature in bundle.feature_names}])


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value
