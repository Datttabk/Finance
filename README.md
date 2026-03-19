# AI-Based Personalized Investment Recommendation System

An end-to-end machine learning system that provides **personalised investment allocation recommendations** based on user financial and demographic data, powered by **Random Forest** models.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Synthetic Data Generator** | Generates realistic investor profiles with rule-based allocations |
| **Risk Classification** | Random Forest Classifier predicts Conservative / Moderate / Aggressive |
| **Allocation Prediction** | Multi-output Random Forest Regressor predicts % across 4 asset classes |
| **Streamlit Web App** | Modern dark-themed UI with interactive Plotly pie chart |
| **Normalised Outputs** | Predicted allocations always sum to exactly 100% |

## 📁 Project Structure

```
investment-recommender/
├── data_generation.py    # Synthetic dataset generator
├── preprocessing.py      # Encoding, scaling, train/test split
├── model_training.py     # RF Classifier + Regressor training
├── model_evaluation.py   # Accuracy, MAE, RMSE, R² metrics
├── utils.py              # Validation, encoding, prediction pipeline
├── train.py              # Main pipeline orchestration script
├── app.py                # Streamlit web application
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── data/                 # Generated CSV (created by train.py)
│   └── investment_data.csv
└── models/               # Saved models & transformers (created by train.py)
    ├── rf_classifier.pkl
    ├── rf_regressor.pkl
    ├── label_encoders.pkl
    ├── scaler.pkl
    └── risk_label_encoder.pkl
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
# Navigate to the project directory
cd investment-recommender

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Models

```bash
python train.py
```

This runs the full pipeline: data generation → preprocessing → training → evaluation. It prints classifier accuracy, confusion matrix, and per-asset MAE / RMSE / R² scores.

### 3. Launch the App

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`). Fill in your investor profile in the sidebar and click **Get Recommendation**.

---

## 🧠 How It Works

### Input Features

| Feature | Type | Range / Values |
|---------|------|----------------|
| Age | Numerical | 18 – 65 |
| Annual Income | Numerical | > 0 |
| Monthly Savings % | Numerical | 0 – 100 |
| Risk Tolerance | Categorical | Low, Medium, High |
| Investment Goal | Categorical | Short-term, Long-term, Wealth Growth |
| Investment Horizon | Numerical | 1 – 30 years |

### Output

- **Risk Category**: Conservative / Moderate / Aggressive
- **Allocation (%)**: Stocks, Gold, Cryptocurrency, Savings / Fixed Deposits

### Models

| Model | Purpose | Algorithm |
|-------|---------|-----------|
| Classifier | Risk category prediction | `RandomForestClassifier(n_estimators=200)` |
| Regressor | Multi-output allocation | `RandomForestRegressor(n_estimators=200)` |

### Allocation Rules (Synthetic Data)

- Higher income + high risk tolerance → more Stocks / Crypto
- Low risk tolerance → more Savings / Gold
- Long investment horizon → higher equity allocation
- Short-term goals → safer assets (Gold, Savings/FD)

---

## 🧪 Sample Test Cases

| Profile | Age | Income | Savings % | Risk | Goal | Horizon | Expected Category |
|---------|-----|--------|-----------|------|------|---------|-------------------|
| Conservative Saver | 55 | $45k | 40% | Low | Short-term | 3 yr | Conservative |
| Balanced Investor | 35 | $85k | 25% | Medium | Long-term | 10 yr | Moderate |
| Aggressive Growth | 28 | $120k | 20% | High | Wealth Growth | 15 yr | Aggressive |

---

## 📦 Dependencies

- Python 3.10+
- numpy, pandas
- scikit-learn
- joblib
- streamlit
- plotly, matplotlib

---

## 📝 License

This project is provided for educational and demonstration purposes.
