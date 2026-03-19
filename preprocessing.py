"""
preprocessing.py
================
Data preprocessing pipeline for the Investment Recommendation System.

Responsibilities:
    1. Encode categorical features (LabelEncoder).
    2. Scale numerical features (StandardScaler).
    3. Split into train / test sets with stratification.
    4. Persist fitted transformers for inference reuse.
"""

import os
from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "Age",
    "Annual_Income",
    "Monthly_Savings_Pct",
    "Risk_Tolerance",
    "Investment_Goal",
    "Investment_Horizon",
]

CATEGORICAL_COLUMNS: list[str] = ["Risk_Tolerance", "Investment_Goal"]

NUMERICAL_COLUMNS: list[str] = [
    "Age",
    "Annual_Income",
    "Monthly_Savings_Pct",
    "Investment_Horizon",
]

TARGET_CLASSIFIER: str = "Risk_Category"

TARGET_REGRESSOR: list[str] = [
    "Stocks_Pct",
    "Gold_Pct",
    "Crypto_Pct",
    "Savings_FD_Pct",
]

ARTIFACTS_DIR: str = "models"

TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class PreprocessedData:
    """Container for preprocessed splits and metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_clf_train: np.ndarray
    y_clf_test: np.ndarray
    y_reg_train: np.ndarray
    y_reg_test: np.ndarray
    label_encoders: dict[str, LabelEncoder]
    scaler: StandardScaler
    risk_label_encoder: LabelEncoder


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------
def encode_categoricals(
    df: pd.DataFrame,
    columns: list[str],
    encoders: Optional[dict[str, LabelEncoder]] = None,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (modified in-place on a copy).
    columns : list[str]
        Columns to encode.
    encoders : dict | None
        Pre-fitted encoders (for inference). If *None*, new encoders are fitted.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, LabelEncoder]]
        Encoded dataframe and the fitted encoders.
    """
    df = df.copy()
    fitted_encoders: dict[str, LabelEncoder] = encoders or {}

    for col in columns:
        if col not in fitted_encoders:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            fitted_encoders[col] = le
        else:
            df[col] = fitted_encoders[col].transform(df[col])

    return df, fitted_encoders


def scale_numericals(
    df: pd.DataFrame,
    columns: list[str],
    scaler: Optional[StandardScaler] = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardise numerical columns to zero mean, unit variance.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (modified in-place on a copy).
    columns : list[str]
        Columns to scale.
    scaler : StandardScaler | None
        Pre-fitted scaler (for inference). If *None*, a new scaler is fitted.

    Returns
    -------
    tuple[pd.DataFrame, StandardScaler]
        Scaled dataframe and the fitted scaler.
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[columns] = scaler.fit_transform(df[columns])
    else:
        df[columns] = scaler.transform(df[columns])
    return df, scaler


def preprocess(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_dir: str = ARTIFACTS_DIR,
) -> PreprocessedData:
    """Run full preprocessing pipeline.

    Steps:
        1. Encode categorical features.
        2. Encode the risk-category target.
        3. Scale numerical features.
        4. Split into train / test.
        5. Save transformers to disk.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset (output of ``data_generation.generate_dataset``).
    test_size : float
        Fraction of data reserved for test set.
    random_state : int
        Random seed for train-test split.
    save_dir : str
        Directory to persist transformers.

    Returns
    -------
    PreprocessedData
        Dataclass with all preprocessed arrays and transformers.
    """
    # 1. Encode feature categoricals
    df_encoded, label_encoders = encode_categoricals(df, CATEGORICAL_COLUMNS)

    # 2. Encode target label
    risk_le = LabelEncoder()
    df_encoded[TARGET_CLASSIFIER] = risk_le.fit_transform(
        df_encoded[TARGET_CLASSIFIER]
    )

    # 3. Scale numericals
    df_encoded, scaler = scale_numericals(df_encoded, NUMERICAL_COLUMNS)

    # 4. Prepare arrays
    X = df_encoded[FEATURE_COLUMNS].values
    y_clf = df_encoded[TARGET_CLASSIFIER].values
    y_reg = df_encoded[TARGET_REGRESSOR].values

    # 5. Train-test split (stratify on risk category)
    (
        X_train, X_test,
        y_clf_train, y_clf_test,
        y_reg_train, y_reg_test,
    ) = train_test_split(
        X, y_clf, y_reg,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf,
    )

    # 6. Persist transformers
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(label_encoders, os.path.join(save_dir, "label_encoders.pkl"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(risk_le, os.path.join(save_dir, "risk_label_encoder.pkl"))
    print(f"[preprocessing] Transformers saved → {save_dir}/")

    print(
        f"[preprocessing] Train: {X_train.shape[0]} samples, "
        f"Test: {X_test.shape[0]} samples"
    )

    return PreprocessedData(
        X_train=X_train,
        X_test=X_test,
        y_clf_train=y_clf_train,
        y_clf_test=y_clf_test,
        y_reg_train=y_reg_train,
        y_reg_test=y_reg_test,
        label_encoders=label_encoders,
        scaler=scaler,
        risk_label_encoder=risk_le,
    )
