from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_scoring.schema import TARGET_COLUMN


@pytest.fixture
def credit_frame() -> pd.DataFrame:
    """Small schema-valid fixture for software tests only, not model evaluation."""
    rng = np.random.default_rng(17)
    rows = []
    for index in range(120):
        risk = index % 3 == 0
        rows.append(
            {
                "checking_status": "<0" if risk else ">=200",
                "duration": int(rng.integers(6, 48)),
                "credit_history": "delayed" if risk else "paid",
                "purpose": "car" if index % 2 else "furniture",
                "credit_amount": int(rng.integers(800, 9000)),
                "savings_status": "<100" if risk else ">=1000",
                "employment": "<1" if risk else ">=7",
                "installment_commitment": int(rng.integers(1, 5)),
                "personal_status": "single" if index % 2 else "married",
                "other_parties": "none",
                "residence_since": int(rng.integers(1, 5)),
                "property_magnitude": "car" if risk else "real_estate",
                "age": int(rng.integers(20, 72)),
                "other_payment_plans": "none",
                "housing": "rent" if risk else "own",
                "existing_credits": int(rng.integers(1, 4)),
                "job": "skilled",
                "num_dependents": int(rng.integers(1, 3)),
                "own_telephone": "yes" if not risk else "none",
                "foreign_worker": "yes",
                TARGET_COLUMN: "bad" if risk else "good",
            }
        )
    return pd.DataFrame(rows)
