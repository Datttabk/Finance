"""
model_training.py
=================
Trains the two core Random Forest models for the Investment Recommendation
System:

1. **RandomForestClassifier** — predicts the investor risk category
   (Conservative / Moderate / Aggressive).
2. **RandomForestRegressor** — predicts percentage allocations across
   asset classes (Stocks, Gold, Crypto, Savings/FD).

Both trained models are persisted via ``joblib`` for downstream inference.
"""

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_ESTIMATORS: int = 200
RANDOM_STATE: int = 42
MODELS_DIR: str = "models"

CLASSIFIER_FILENAME: str = "rf_classifier.pkl"
REGRESSOR_FILENAME: str = "rf_regressor.pkl"


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = N_ESTIMATORS,
    random_state: int = RANDOM_STATE,
    save_dir: str = MODELS_DIR,
) -> RandomForestClassifier:
    """Train and save a Random Forest Classifier for risk categorisation.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix.
    y_train : np.ndarray
        Training labels (encoded risk categories).
    n_estimators : int
        Number of trees in the forest.
    random_state : int
        Random seed for reproducibility.
    save_dir : str
        Directory where the model will be saved.

    Returns
    -------
    RandomForestClassifier
        The fitted classifier.
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, CLASSIFIER_FILENAME)
    joblib.dump(clf, model_path)
    print(f"[model_training] Classifier saved → {model_path}")

    return clf


def train_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = N_ESTIMATORS,
    random_state: int = RANDOM_STATE,
    save_dir: str = MODELS_DIR,
) -> RandomForestRegressor:
    """Train and save a Random Forest Regressor for allocation prediction.

    The regressor is a multi-output model — it predicts all four allocation
    percentages simultaneously.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix.
    y_train : np.ndarray
        Training targets of shape ``(n_samples, 4)`` — one column per asset.
    n_estimators : int
        Number of trees in the forest.
    random_state : int
        Random seed for reproducibility.
    save_dir : str
        Directory where the model will be saved.

    Returns
    -------
    RandomForestRegressor
        The fitted regressor.
    """
    reg = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, REGRESSOR_FILENAME)
    joblib.dump(reg, model_path)
    print(f"[model_training] Regressor saved → {model_path}")

    return reg
