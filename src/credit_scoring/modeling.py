from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .bundle import ModelBundle
from .metrics import EvaluationMetrics, evaluate_binary_classifier, find_cost_optimal_threshold
from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, POSITIVE_CLASS, TARGET_COLUMN


@dataclass
class TrainingResult:
    bundle: ModelBundle
    validation_metrics: dict[str, EvaluationMetrics]
    test_metrics: EvaluationMetrics
    training_features: pd.DataFrame
    test_features: pd.DataFrame
    test_target: pd.Series


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_models(random_state: int) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        n_jobs=1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_credit_model(
    frame: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.20,
    validation_size: float = 0.25,
) -> TrainingResult:
    """Fit candidate models using train/validation/test separation.

    `validation_size` is relative to the training remainder. The default split is
    60% train, 20% validation, and 20% untouched test.
    """
    features = frame.loc[:, NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    target = frame[TARGET_COLUMN].astype(str).copy()
    if target.nunique() != 2 or set(target.unique()) != {"good", "bad"}:
        raise ValueError("Training target must contain both good and bad classes.")

    x_remainder, x_test, y_remainder, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_remainder,
        y_remainder,
        test_size=validation_size,
        stratify=y_remainder,
        random_state=random_state,
    )

    validation_metrics: dict[str, EvaluationMetrics] = {}
    fitted_candidates: dict[str, Pipeline] = {}
    y_validation_good = (y_validation == POSITIVE_CLASS).to_numpy()
    for name, pipeline in build_candidate_models(random_state).items():
        pipeline.fit(x_train, y_train)
        probability = _probability_good(pipeline, x_validation)
        threshold = find_cost_optimal_threshold(y_validation_good, probability)
        validation_metrics[name] = evaluate_binary_classifier(y_validation_good, probability, threshold)
        fitted_candidates[name] = pipeline

    selected_name = min(
        validation_metrics,
        key=lambda name: (
            validation_metrics[name].expected_cost,
            -validation_metrics[name].roc_auc,
            validation_metrics[name].brier_score,
        ),
    )
    selected_threshold = validation_metrics[selected_name].threshold
    # Refit the selected candidate on all non-test data. The decision threshold
    # remains locked from the validation stage to keep the test evaluation honest.
    selected_pipeline = clone(build_candidate_models(random_state)[selected_name])
    x_fit = pd.concat([x_train, x_validation], axis=0)
    y_fit = pd.concat([y_train, y_validation], axis=0)
    selected_pipeline.fit(x_fit, y_fit)

    test_probability = _probability_good(selected_pipeline, x_test)
    test_metrics = evaluate_binary_classifier(
        (y_test == POSITIVE_CLASS).to_numpy(), test_probability, selected_threshold
    )
    metadata: dict[str, Any] = {
        "selected_model": selected_name,
        "positive_class": POSITIVE_CLASS,
        "split": {"train": len(x_train), "validation": len(x_validation), "test": len(x_test)},
        "validation_metrics": {name: metrics.to_dict() for name, metrics in validation_metrics.items()},
        "test_metrics": test_metrics.to_dict(),
    }
    bundle = ModelBundle(
        pipeline=selected_pipeline,
        model_name=selected_name,
        threshold=selected_threshold,
        reference_profile=_reference_profile(x_fit),
        metadata=metadata,
    )
    return TrainingResult(
        bundle=bundle,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        training_features=x_fit,
        test_features=x_test,
        test_target=y_test,
    )


def _probability_good(pipeline: Pipeline, features: pd.DataFrame):
    probabilities = pipeline.predict_proba(features)
    classes = list(pipeline.classes_)
    return probabilities[:, classes.index(POSITIVE_CLASS)]


def _reference_profile(features: pd.DataFrame) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        profile[column] = float(features[column].median())
    for column in CATEGORICAL_FEATURES:
        mode = features[column].mode(dropna=True)
        profile[column] = str(mode.iloc[0]) if not mode.empty else "missing"
    return profile
