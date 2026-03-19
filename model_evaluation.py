"""
model_evaluation.py
===================
Evaluation utilities for both the classifier and regressor models used in the
Investment Recommendation System.

Classifier metrics:
    - Accuracy
    - Classification report (precision, recall, F1)
    - Confusion matrix

Regressor metrics (per output column):
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - R² score
"""

from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALLOCATION_NAMES: list[str] = [
    "Stocks (%)",
    "Gold (%)",
    "Crypto (%)",
    "Savings/FD (%)",
]


def evaluate_classifier(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_names: Optional[list[str]] = None,
) -> dict:
    """Evaluate the risk-category classifier.

    Parameters
    ----------
    clf : RandomForestClassifier
        Trained classifier.
    X_test : np.ndarray
        Test feature matrix.
    y_test : np.ndarray
        True encoded labels.
    target_names : list[str] | None
        Human-readable class labels for the report.

    Returns
    -------
    dict
        Dictionary containing accuracy, report string, and confusion matrix.
    """
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=target_names, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 60)
    print("CLASSIFIER EVALUATION — Risk Category")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}")
    print(f"\nClassification Report:\n{report}")
    print(f"Confusion Matrix:\n{cm}\n")

    return {"accuracy": acc, "report": report, "confusion_matrix": cm}


def evaluate_regressor(
    reg: RandomForestRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    column_names: Optional[list[str]] = None,
) -> dict:
    """Evaluate the allocation regressor.

    Parameters
    ----------
    reg : RandomForestRegressor
        Trained multi-output regressor.
    X_test : np.ndarray
        Test feature matrix.
    y_test : np.ndarray
        True allocation percentages, shape ``(n, 4)``.
    column_names : list[str] | None
        Names of the four output columns.

    Returns
    -------
    dict
        Per-column MAE, RMSE, R² and aggregate summaries.
    """
    if column_names is None:
        column_names = ALLOCATION_NAMES

    y_pred = reg.predict(X_test)

    print("=" * 60)
    print("REGRESSOR EVALUATION — Allocation Prediction")
    print("=" * 60)

    results: dict[str, dict[str, float]] = {}
    for i, name in enumerate(column_names):
        mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
        rmse = float(np.sqrt(mean_squared_error(y_test[:, i], y_pred[:, i])))
        r2 = r2_score(y_test[:, i], y_pred[:, i])

        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        print(f"  {name:<16s}  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.4f}")

    # Overall metrics
    overall_mae = mean_absolute_error(y_test, y_pred)
    overall_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    overall_r2 = r2_score(y_test, y_pred)

    print(f"\n  {'OVERALL':<16s}  MAE={overall_mae:.3f}  RMSE={overall_rmse:.3f}  R²={overall_r2:.4f}")

    # Check allocation sum
    pred_sums = y_pred.sum(axis=1)
    print(
        f"\n  Predicted allocation sums — "
        f"min: {pred_sums.min():.2f}, max: {pred_sums.max():.2f}, "
        f"mean: {pred_sums.mean():.2f}"
    )
    print()

    results["overall"] = {
        "MAE": overall_mae,
        "RMSE": overall_rmse,
        "R2": overall_r2,
    }
    return results
