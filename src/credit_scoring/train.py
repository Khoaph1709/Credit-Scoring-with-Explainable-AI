from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bundle import save_bundle
from .data import fetch_uci_german_credit, load_csv
from .explain import global_permutation_importance
from .modeling import train_credit_model
from .schema import TARGET_COLUMN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the reproducible credit scoring XAI benchmark.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--uci", action="store_true", help="Download UCI Statlog German Credit Data.")
    source.add_argument("--csv", type=Path, help="CSV following the project feature contract.")
    parser.add_argument("--target-column", default=TARGET_COLUMN)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = fetch_uci_german_credit() if args.uci else load_csv(args.csv, target_column=args.target_column)
    result = train_credit_model(frame, random_state=args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    save_bundle(result.bundle, output_dir / "model_bundle.joblib")
    importance = global_permutation_importance(
        result.bundle,
        result.test_features,
        result.test_target,
        random_state=args.seed,
    )
    metrics = {
        "selected_model": result.bundle.model_name,
        "validation_metrics": {name: value.to_dict() for name, value in result.validation_metrics.items()},
        "test_metrics": result.test_metrics.to_dict(),
        "decision_threshold": result.bundle.threshold,
    }
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(output_dir / "global_feature_importance.json", importance)
    _write_json(output_dir / "reference_profile.json", result.bundle.reference_profile)
    _write_model_card(output_dir / "MODEL_CARD.md", metrics, importance)
    print(json.dumps(metrics, indent=2))
    print(f"Saved model artifacts to {output_dir.resolve()}")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_model_card(path: Path, metrics: dict, importance: list[dict]) -> None:
    top_features = "\n".join(
        f"| {row['feature']} | {row['importance_mean']:.4f} | {row['importance_std']:.4f} |"
        for row in importance[:10]
    )
    test = metrics["test_metrics"]
    text = f"""# Model Card

## Intended use

This artifact is an educational benchmark for model development and explainability research. It is
**not** an automated approval, denial, pricing, or adverse-action system. Human review, legal review,
fairness assessment, documentation of data provenance, and monitoring are required before real-world use.

## Selection protocol

Candidate models are selected on validation data by the UCI asymmetric cost. The untouched test set
is used only for final reporting. The chosen approval threshold is `{metrics['decision_threshold']:.4f}`.

## Hold-out test metrics

| Metric | Value |
|---|---:|
| ROC-AUC | {test['roc_auc']:.4f} |
| Average precision | {test['average_precision']:.4f} |
| Brier score | {test['brier_score']:.4f} |
| Accuracy | {test['accuracy']:.4f} |
| Mean expected cost | {test['expected_cost']:.4f} |
| False-good rate | {test['false_good_rate']:.4f} |
| False-bad rate | {test['false_bad_rate']:.4f} |

## Global permutation importance

| Feature | Mean ROC-AUC decrease | Standard deviation |
|---|---:|---:|
{top_features}

## Limitations

Permutation and local contrastive explanations describe associations learned by this model; they are not
causal explanations. The German Credit benchmark is historical and small, so it must not be treated as
representative of current applicants or used to make real credit decisions.
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
