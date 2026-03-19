"""
utils.py
========
Helper utilities for the Investment Recommendation System.

Provides:
    - Input validation
    - Raw-input encoding using saved transformers
    - End-to-end prediction pipeline (classifier + regressor + normalisation)
"""

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODELS_DIR: str = "models"

VALID_RISK_TOLERANCE: list[str] = ["Low", "Medium", "High"]
VALID_INVESTMENT_GOAL: list[str] = ["Short-term", "Long-term", "Wealth Growth"]

ALLOCATION_LABELS: list[str] = [
    "Stocks (%)",
    "Gold (%)",
    "Cryptocurrency (%)",
    "Savings / Fixed Deposits (%)",
]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_inputs(
    age: int,
    annual_income: float,
    monthly_savings_pct: float,
    risk_tolerance: str,
    investment_goal: str,
    investment_horizon: int,
) -> list[str]:
    """Validate user inputs and return a list of error messages (empty if valid).

    Parameters
    ----------
    age : int
        Investor age (18–65).
    annual_income : float
        Annual income in currency units (must be > 0).
    monthly_savings_pct : float
        Percentage of monthly income saved (0-100).
    risk_tolerance : str
        One of Low / Medium / High.
    investment_goal : str
        One of Short-term / Long-term / Wealth Growth.
    investment_horizon : int
        Investment period in years (1-30).

    Returns
    -------
    list[str]
        Error messages; empty if all inputs are valid.
    """
    errors: list[str] = []

    if not isinstance(age, (int, float)) or not (18 <= age <= 65):
        errors.append("Age must be an integer between 18 and 65.")
    if not isinstance(annual_income, (int, float)) or annual_income <= 0:
        errors.append("Annual Income must be a positive number.")
    if not isinstance(monthly_savings_pct, (int, float)) or not (
        0 <= monthly_savings_pct <= 100
    ):
        errors.append("Monthly Savings Percentage must be between 0 and 100.")
    if risk_tolerance not in VALID_RISK_TOLERANCE:
        errors.append(
            f"Risk Tolerance must be one of {VALID_RISK_TOLERANCE}."
        )
    if investment_goal not in VALID_INVESTMENT_GOAL:
        errors.append(
            f"Investment Goal must be one of {VALID_INVESTMENT_GOAL}."
        )
    if not isinstance(investment_horizon, (int, float)) or not (
        1 <= investment_horizon <= 30
    ):
        errors.append("Investment Horizon must be between 1 and 30 years.")

    return errors


# ---------------------------------------------------------------------------
# Encoding helper
# ---------------------------------------------------------------------------
def encode_input(
    age: int,
    annual_income: float,
    monthly_savings_pct: float,
    risk_tolerance: str,
    investment_goal: str,
    investment_horizon: int,
    models_dir: str = MODELS_DIR,
) -> np.ndarray:
    """Transform raw user inputs into a model-ready feature vector.

    Loads the saved ``LabelEncoders`` and ``StandardScaler`` from *models_dir*
    and applies them to produce a single encoded sample.

    Returns
    -------
    np.ndarray
        Encoded feature vector of shape ``(1, n_features)``.
    """
    label_encoders = joblib.load(
        os.path.join(models_dir, "label_encoders.pkl")
    )
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))

    # Build a single-row DataFrame mirroring training layout
    row = pd.DataFrame(
        [
            {
                "Age": age,
                "Annual_Income": annual_income,
                "Monthly_Savings_Pct": monthly_savings_pct,
                "Risk_Tolerance": risk_tolerance,
                "Investment_Goal": investment_goal,
                "Investment_Horizon": investment_horizon,
            }
        ]
    )

    # Encode categoricals
    for col in CATEGORICAL_COLUMNS:
        row[col] = label_encoders[col].transform(row[col])

    # Scale numericals
    row[NUMERICAL_COLUMNS] = scaler.transform(row[NUMERICAL_COLUMNS])

    return row[FEATURE_COLUMNS].values


# ---------------------------------------------------------------------------
# Prediction pipeline
# ---------------------------------------------------------------------------
def predict_allocation(
    age: int,
    annual_income: float,
    monthly_savings_pct: float,
    risk_tolerance: str,
    investment_goal: str,
    investment_horizon: int,
    models_dir: str = MODELS_DIR,
) -> dict[str, Any]:
    """End-to-end prediction: encode → classify → regress → normalise.

    Parameters
    ----------
    (same as validate_inputs)

    Returns
    -------
    dict
        ``risk_category`` (str) and ``allocations`` dict mapping asset names to
        rounded percentages that sum to 100%.
    """
    # 1. Validate
    errors = validate_inputs(
        age, annual_income, monthly_savings_pct,
        risk_tolerance, investment_goal, investment_horizon,
    )
    if errors:
        raise ValueError("Invalid inputs:\n" + "\n".join(errors))

    # 2. Encode
    X = encode_input(
        age, annual_income, monthly_savings_pct,
        risk_tolerance, investment_goal, investment_horizon,
        models_dir=models_dir,
    )

    # 3. Classify risk category
    clf = joblib.load(os.path.join(models_dir, "rf_classifier.pkl"))
    risk_le = joblib.load(os.path.join(models_dir, "risk_label_encoder.pkl"))
    risk_encoded = clf.predict(X)[0]
    risk_category: str = risk_le.inverse_transform([risk_encoded])[0]

    # 4. Predict allocations
    reg = joblib.load(os.path.join(models_dir, "rf_regressor.pkl"))
    raw_pcts = reg.predict(X)[0]

    # 5. Normalise to exactly 100%
    raw_pcts = np.clip(raw_pcts, 0.0, None)
    total = raw_pcts.sum()
    if total > 0:
        normalised = (raw_pcts / total) * 100.0
    else:
        normalised = np.array([25.0, 25.0, 25.0, 25.0])
    normalised = np.round(normalised, 2)
    normalised[-1] = round(100.0 - normalised[:-1].sum(), 2)

    allocations = dict(zip(ALLOCATION_LABELS, normalised.tolist()))

    return {"risk_category": risk_category, "allocations": allocations}
