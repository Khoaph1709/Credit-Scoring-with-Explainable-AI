from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score

from .schema import FALSE_BAD_COST, FALSE_GOOD_COST


@dataclass(frozen=True)
class EvaluationMetrics:
    roc_auc: float
    average_precision: float
    brier_score: float
    accuracy: float
    expected_cost: float
    threshold: float
    false_good_rate: float
    false_bad_rate: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def expected_cost(y_true_good: np.ndarray, probability_good: np.ndarray, threshold: float) -> float:
    """Mean UCI cost under a good-credit approval threshold."""
    y_true = np.asarray(y_true_good, dtype=bool)
    predicted_good = np.asarray(probability_good) >= threshold
    false_good = (~y_true) & predicted_good
    false_bad = y_true & (~predicted_good)
    return float((FALSE_GOOD_COST * false_good.sum() + FALSE_BAD_COST * false_bad.sum()) / len(y_true))


def find_cost_optimal_threshold(y_true_good: np.ndarray, probability_good: np.ndarray) -> float:
    """Select a threshold on validation data only; never tune on held-out test data."""
    probabilities = np.asarray(probability_good, dtype=float)
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    costs = np.asarray([expected_cost(y_true_good, probabilities, candidate) for candidate in candidates])
    # On a cost tie, prefer the stricter threshold because false-good errors are costlier.
    return float(candidates[costs == costs.min()].max())


def evaluate_binary_classifier(
    y_true_good: np.ndarray,
    probability_good: np.ndarray,
    threshold: float,
) -> EvaluationMetrics:
    y_true = np.asarray(y_true_good, dtype=bool)
    probability = np.clip(np.asarray(probability_good, dtype=float), 1e-7, 1 - 1e-7)
    predicted = probability >= threshold
    negatives = max((~y_true).sum(), 1)
    positives = max(y_true.sum(), 1)
    return EvaluationMetrics(
        roc_auc=float(roc_auc_score(y_true, probability)),
        average_precision=float(average_precision_score(y_true, probability)),
        brier_score=float(brier_score_loss(y_true, probability)),
        accuracy=float(accuracy_score(y_true, predicted)),
        expected_cost=expected_cost(y_true, probability, threshold),
        threshold=float(threshold),
        false_good_rate=float(((~y_true) & predicted).sum() / negatives),
        false_bad_rate=float((y_true & (~predicted)).sum() / positives),
    )
