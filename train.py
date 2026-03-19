#!/usr/bin/env python3
"""
train.py
========
Main orchestration script for the Investment Recommendation System.

Runs the full pipeline:
    1. Generate synthetic dataset
    2. Preprocess (encode, scale, split)
    3. Train Random Forest Classifier + Regressor
    4. Evaluate both models

Usage:
    python train.py
"""

import time

from data_generation import generate_dataset
from model_evaluation import evaluate_classifier, evaluate_regressor
from model_training import train_classifier, train_regressor
from preprocessing import preprocess


def main() -> None:
    """Execute the complete training pipeline."""
    start = time.time()

    print("=" * 60)
    print("  AI-Based Personalized Investment Recommendation System")
    print("  Training Pipeline")
    print("=" * 60)

    # ---- Step 1: Generate data -------------------------------------------
    print("\n▶ Step 1 / 4 — Generating synthetic dataset …")
    df = generate_dataset(n_samples=1000, output_path="data/investment_data.csv")
    print(f"  Dataset shape: {df.shape}")

    # ---- Step 2: Preprocess -----------------------------------------------
    print("\n▶ Step 2 / 4 — Preprocessing data …")
    data = preprocess(df)

    # ---- Step 3: Train models ---------------------------------------------
    print("\n▶ Step 3 / 4 — Training models …")
    clf = train_classifier(data.X_train, data.y_clf_train)
    reg = train_regressor(data.X_train, data.y_reg_train)

    # ---- Step 4: Evaluate -------------------------------------------------
    print("\n▶ Step 4 / 4 — Evaluating models …")
    target_names = list(data.risk_label_encoder.classes_)
    evaluate_classifier(clf, data.X_test, data.y_clf_test, target_names=target_names)
    evaluate_regressor(reg, data.X_test, data.y_reg_test)

    elapsed = time.time() - start
    print(f"✅ Pipeline completed in {elapsed:.1f}s")
    print("   Models saved in ./models/")
    print("   Run the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
