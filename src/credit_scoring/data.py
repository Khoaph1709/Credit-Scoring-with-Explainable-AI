from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .schema import ALL_FEATURES, NEGATIVE_CLASS, POSITIVE_CLASS, TARGET_COLUMN

UCI_FEATURE_ORDER = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]


def fetch_uci_german_credit() -> pd.DataFrame:
    """Download UCI Statlog German Credit data and return its documented schema.

    The downloaded data are a benchmark only. They must not be used to make
    automated decisions about real applicants.
    """
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:  # pragma: no cover - installation failure is explicit
        raise RuntimeError("Install ucimlrepo to download the UCI benchmark.") from exc

    dataset = fetch_ucirepo(id=144)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    if features.shape[1] != len(UCI_FEATURE_ORDER):
        raise ValueError(
            f"Expected {len(UCI_FEATURE_ORDER)} UCI features, received {features.shape[1]}. "
            "The upstream dataset schema may have changed."
        )
    features.columns = UCI_FEATURE_ORDER
    raw_target = target.iloc[:, 0]
    frame = features.copy()
    frame[TARGET_COLUMN] = _normalise_target(raw_target)
    validate_dataframe(frame, require_target=True)
    return frame


def load_csv(path: str | Path, target_column: str = TARGET_COLUMN) -> pd.DataFrame:
    """Load a local dataset that follows the project feature contract."""
    frame = pd.read_csv(path)
    if target_column != TARGET_COLUMN and target_column in frame.columns:
        frame = frame.rename(columns={target_column: TARGET_COLUMN})
    validate_dataframe(frame, require_target=True)
    frame = frame.copy()
    frame[TARGET_COLUMN] = _normalise_target(frame[TARGET_COLUMN])
    return frame


def validate_dataframe(frame: pd.DataFrame, require_target: bool = False) -> None:
    required = set(ALL_FEATURES)
    if require_target:
        required.add(TARGET_COLUMN)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Dataset has no rows.")
    if frame[list(ALL_FEATURES)].isnull().all(axis=None):
        raise ValueError("All model features are missing.")


def _normalise_target(values: pd.Series) -> pd.Series:
    mapping: dict[Any, str] = {
        1: POSITIVE_CLASS,
        2: NEGATIVE_CLASS,
        "1": POSITIVE_CLASS,
        "2": NEGATIVE_CLASS,
        "good": POSITIVE_CLASS,
        "bad": NEGATIVE_CLASS,
        "Good": POSITIVE_CLASS,
        "Bad": NEGATIVE_CLASS,
    }
    normalised = values.map(mapping)
    unknown = values[normalised.isna()].drop_duplicates().tolist()
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}. Expected good/bad or UCI 1/2 labels.")
    return normalised
