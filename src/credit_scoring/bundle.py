from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .schema import ALL_FEATURES, POSITIVE_CLASS


@dataclass
class ModelBundle:
    """Portable artifact containing one fitted pipeline and its decision policy."""

    pipeline: Any
    model_name: str
    threshold: float
    feature_names: list[str] = field(default_factory=lambda: list(ALL_FEATURES))
    reference_profile: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_probability_good(self, frame: pd.DataFrame) -> np.ndarray:
        self._validate_features(frame)
        probabilities = self.pipeline.predict_proba(frame[self.feature_names])
        classes = list(self.pipeline.classes_)
        if POSITIVE_CLASS not in classes:
            raise ValueError(f"Fitted model does not contain positive class {POSITIVE_CLASS!r}.")
        return probabilities[:, classes.index(POSITIVE_CLASS)]

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        probability = self.predict_probability_good(frame)
        decision = np.where(probability >= self.threshold, POSITIVE_CLASS, "bad")
        return pd.DataFrame(
            {
                "probability_good": probability,
                "decision": decision,
                "threshold": self.threshold,
            },
            index=frame.index,
        )

    def _validate_features(self, frame: pd.DataFrame) -> None:
        missing = sorted(set(self.feature_names).difference(frame.columns))
        if missing:
            raise ValueError(f"Input is missing required features: {', '.join(missing)}")


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)


def load_bundle(path: str | Path) -> ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Artifact is not a compatible ModelBundle.")
    return bundle
