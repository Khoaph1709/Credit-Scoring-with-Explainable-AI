# Credit Scoring with Explainable AI

A reproducible **educational credit-risk benchmark** that trains a cost-sensitive classifier on the UCI Statlog German Credit dataset, exposes scores through a FastAPI service, and produces global and local model-behaviour explanations.

> **Responsible-use boundary.** This repository is for learning, benchmarking, and model-development demonstrations only. It is **not** an automated approval, denial, pricing, or adverse-action system. Do not use it to make decisions about real people without qualified human review, legal/compliance review, documented data provenance, fairness assessment, monitoring, and a complete governance process.

The built-in UCI benchmark contains 1,000 records and 20 features for a good/bad credit-risk classification task. Its published cost matrix treats a false-good prediction as more costly than a false-bad prediction, which is reflected in this project's threshold-selection protocol. [1]

## Features

| Area | Implementation |
|---|---|
| Reproducible data pipeline | Loads the UCI German Credit benchmark or a schema-compatible local CSV, validates columns, and normalizes target labels. |
| Leakage-aware modelling | Uses a stratified 60/20/20 train/validation/test split; preprocessing occurs only inside the fitted pipeline. |
| Candidate models | Compares class-balanced logistic regression and random forest. |
| Cost-sensitive policy | Selects model and acceptance threshold on validation data using UCI's asymmetric error cost; reports final metrics once on untouched test data. |
| Explainability | Provides hold-out permutation importance and one-feature-at-a-time local contrastive explanations. |
| Portable artifacts | Persists fitted pipeline, reference profile, decision threshold, metrics, model card, and explanation files. |
| API | Serves `/health`, `/metadata`, `/predict`, and `/explain` with FastAPI. |
| Quality controls | Includes pytest tests and a GitHub Actions CI workflow. |

## Project structure

```text
.
├── src/credit_scoring/
│   ├── data.py          # UCI/CSV ingestion and schema checks
│   ├── modeling.py      # split, preprocessing, training and selection
│   ├── metrics.py       # cost-sensitive threshold and evaluations
│   ├── explain.py       # global and local explanations
│   ├── bundle.py        # portable model artifact
│   ├── train.py         # CLI training entry point
│   └── app.py           # FastAPI service
├── tests/               # unit and API tests
├── .github/workflows/   # CI
├── pyproject.toml
└── README.md
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/Khoaph1709/Credit-Scoring-with-Explainable-AI.git
cd Credit-Scoring-with-Explainable-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## Train on the UCI benchmark

```bash
credit-train --uci --output-dir artifacts/model --seed 42
```

The command writes these reproducible artifacts:

| Artifact | Purpose |
|---|---|
| `model_bundle.joblib` | Fitted preprocessing + selected model + threshold + reference profile. |
| `metrics.json` | Validation comparison and one final hold-out test report. |
| `global_feature_importance.json` | Permutation importance calculated on the test partition. |
| `reference_profile.json` | Training median/mode profile used for local contrastive explanation. |
| `MODEL_CARD.md` | Intended use, metrics, limitations, and top features. |

## Train on a local CSV

A local CSV must contain the 20 documented input columns plus `credit_risk` (`good`/`bad`, or UCI labels `1`/`2`). The schema is intentionally explicit to prevent silent column drift.

```bash
credit-train --csv data/credit.csv --target-column credit_risk --output-dir artifacts/model
```

Required numeric fields are `duration`, `credit_amount`, `installment_commitment`, `residence_since`, `age`, `existing_credits`, and `num_dependents`. Required categorical fields are documented in `src/credit_scoring/schema.py`.

## Serve the API

Train first, then start the local API:

```bash
credit-api
# or
uvicorn credit_scoring.app:app --host 0.0.0.0 --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the generated OpenAPI interface.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "features": {
      "checking_status": "A14", "duration": 12, "credit_history": "A34",
      "purpose": "A43", "credit_amount": 2500, "savings_status": "A65",
      "employment": "A75", "installment_commitment": 2, "personal_status": "A93",
      "other_parties": "A101", "residence_since": 3, "property_magnitude": "A121",
      "age": 35, "other_payment_plans": "A143", "housing": "A152",
      "existing_credits": 1, "job": "A173", "num_dependents": 1,
      "own_telephone": "A192", "foreign_worker": "A201"
    }
  }'
```

Use `POST /explain` with the same body to retrieve a local contrastive explanation. Each contribution compares the record's score against a profile where one feature is replaced by a training reference value. It is an association in the fitted model, **not a causal explanation or an instruction to change an applicant attribute**.

## Evaluation protocol

The project optimizes a threshold on the validation partition only. For the German Credit benchmark, it uses the published asymmetric UCI error costs: false-good = 5 and false-bad = 1. [1] Model selection uses lower validation expected cost, then higher validation ROC-AUC, then lower Brier score. The test partition remains untouched until final reporting.

The reported metrics are ROC-AUC, average precision, Brier score, accuracy, expected cost, false-good rate, and false-bad rate. Metrics do not establish fairness, legal compliance, calibration across subgroups, or suitability for any deployment.

## Explainability scope

| Method | Output | Interpretation limit |
|---|---|---|
| Permutation importance | Change in hold-out ROC-AUC after shuffling each original feature. | Shows model reliance in this dataset, not causal importance. |
| Local contrastive explanation | Score change after replacing one feature with a reference value. | A local association, not a recommendation or counterfactual guarantee. |

## Testing and linting

```bash
pytest
ruff check src tests
```

The test suite validates the model pipeline, schema safeguards, artifact round-trip, API validation, and explanations on a small **software-test fixture**. It does not use a synthetic fixture to claim performance.

## Data and privacy

Do not commit real applicant data, trained artifacts built from confidential data, secrets, or credentials. `data/`, `artifacts/`, `.env`, and serialized model files are ignored by default. The UCI dataset is licensed CC BY 4.0; follow its attribution terms when redistributing or adapting it. [1]

## References

[1] [Hofmann, H. (1994). Statlog (German Credit Data), UCI Machine Learning Repository](https://doi.org/10.24432/C5NC77)

[2] [FastAPI documentation](https://fastapi.tiangolo.com/)

[3] [scikit-learn model evaluation documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)
