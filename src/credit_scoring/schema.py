from __future__ import annotations

from dataclasses import dataclass
from typing import Final

TARGET_COLUMN: Final[str] = "credit_risk"
POSITIVE_CLASS: Final[str] = "good"
NEGATIVE_CLASS: Final[str] = "bad"

NUMERIC_FEATURES: Final[list[str]] = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES: Final[list[str]] = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

ALL_FEATURES: Final[list[str]] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# UCI's published cost matrix: predicting good for an actual bad risk costs 5,
# while predicting bad for an actual good risk costs 1.
FALSE_GOOD_COST: Final[float] = 5.0
FALSE_BAD_COST: Final[float] = 1.0


@dataclass(frozen=True)
class DatasetSchema:
    """Contract expected by the training and inference components."""

    target: str = TARGET_COLUMN
    positive_class: str = POSITIVE_CLASS
    negative_class: str = NEGATIVE_CLASS
    numeric_features: tuple[str, ...] = tuple(NUMERIC_FEATURES)
    categorical_features: tuple[str, ...] = tuple(CATEGORICAL_FEATURES)

    @property
    def features(self) -> tuple[str, ...]:
        return self.numeric_features + self.categorical_features


DEFAULT_SCHEMA = DatasetSchema()
