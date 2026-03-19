"""
data_generation.py
==================
Generates a synthetic dataset of investor profiles with realistic financial
distributions and rule-based investment allocation targets.

Each sample contains:
    - Demographic / financial features (Age, Annual Income, etc.)
    - A derived risk category label (Conservative / Moderate / Aggressive)
    - Target allocation percentages (Stocks, Gold, Crypto, Savings/FD) that
      always sum to 100%.
"""

import os
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

RISK_TOLERANCE_VALUES: list[str] = ["Low", "Medium", "High"]
INVESTMENT_GOAL_VALUES: list[str] = ["Short-term", "Long-term", "Wealth Growth"]

RISK_CATEGORIES: list[str] = ["Conservative", "Moderate", "Aggressive"]

OUTPUT_COLUMNS: list[str] = [
    "Stocks_Pct",
    "Gold_Pct",
    "Crypto_Pct",
    "Savings_FD_Pct",
]


def _assign_risk_category(
    risk_tolerance: str,
    investment_goal: str,
    investment_horizon: int,
) -> str:
    """Derive an investor risk category from tolerance, goal and horizon.

    Rules
    -----
    * High tolerance + (Long-term | Wealth Growth) + horizon >= 7  → Aggressive
    * Low tolerance  + Short-term + horizon < 5                    → Conservative
    * Everything else                                              → Moderate
    """
    if (
        risk_tolerance == "High"
        and investment_goal in ("Long-term", "Wealth Growth")
        and investment_horizon >= 7
    ):
        return "Aggressive"
    if (
        risk_tolerance == "Low"
        and investment_goal == "Short-term"
        and investment_horizon < 5
    ):
        return "Conservative"
    # Lean conservative for low tolerance regardless
    if risk_tolerance == "Low" and investment_horizon < 3:
        return "Conservative"
    # Lean aggressive for high tolerance with longer horizons
    if risk_tolerance == "High" and investment_horizon >= 5:
        return "Aggressive"
    return "Moderate"


def _compute_allocations(
    risk_tolerance: str,
    investment_goal: str,
    investment_horizon: int,
    annual_income: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Generate rule-based allocation percentages that always sum to 100%.

    The base allocation is determined by risk tolerance and goal, then small
    random noise is applied and the result is re-normalised to 100%.
    """
    # ---- base allocation templates (stocks, gold, crypto, savings) --------
    base_templates: dict[str, dict[str, list[float]]] = {
        "Low": {
            "Short-term":    [10, 20, 5,  65],
            "Long-term":     [20, 25, 5,  50],
            "Wealth Growth": [25, 20, 5,  50],
        },
        "Medium": {
            "Short-term":    [25, 20, 10, 45],
            "Long-term":     [35, 20, 15, 30],
            "Wealth Growth": [40, 15, 15, 30],
        },
        "High": {
            "Short-term":    [35, 15, 20, 30],
            "Long-term":     [45, 10, 25, 20],
            "Wealth Growth": [50, 10, 25, 15],
        },
    }

    base = np.array(
        base_templates[risk_tolerance][investment_goal], dtype=np.float64
    )

    # ---- adjustments based on horizon and income -------------------------
    horizon_factor = min(investment_horizon / 30.0, 1.0)  # 0..1
    income_factor = min(annual_income / 200_000.0, 1.0)   # 0..1

    # Longer horizon → shift towards equities / crypto
    base[0] += horizon_factor * 8   # stocks
    base[2] += horizon_factor * 4   # crypto
    base[3] -= horizon_factor * 12  # savings

    # Higher income → slightly more risk appetite
    base[0] += income_factor * 4
    base[2] += income_factor * 2
    base[3] -= income_factor * 6

    # ---- add noise -------------------------------------------------------
    noise = rng.normal(0, 2.5, size=4)
    base += noise

    # ---- clamp negatives and re-normalise to 100 -------------------------
    base = np.clip(base, 1.0, None)  # minimum 1% in every bucket
    base = (base / base.sum()) * 100.0
    base = np.round(base, 2)

    # Fix floating-point residual so sum is exactly 100.00
    base[-1] = round(100.0 - base[:-1].sum(), 2)

    return {
        "Stocks_Pct": base[0],
        "Gold_Pct": base[1],
        "Crypto_Pct": base[2],
        "Savings_FD_Pct": base[3],
    }


def generate_dataset(
    n_samples: int = 1000,
    seed: int = RANDOM_SEED,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """Create a synthetic investor dataset.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate (default 1000).
    seed : int
        Random seed for reproducibility.
    output_path : str | None
        If provided, saves the DataFrame as a CSV.

    Returns
    -------
    pd.DataFrame
        Generated dataset with features, risk category, and allocations.
    """
    rng = np.random.default_rng(seed)

    records: list[dict] = []

    for _ in range(n_samples):
        age = int(rng.integers(18, 66))
        annual_income = round(float(rng.lognormal(mean=10.8, sigma=0.7)), 2)
        monthly_savings_pct = round(float(rng.uniform(5, 60)), 2)
        risk_tolerance = rng.choice(RISK_TOLERANCE_VALUES)
        investment_goal = rng.choice(INVESTMENT_GOAL_VALUES)
        investment_horizon = int(rng.integers(1, 31))  # 1-30 years

        risk_category = _assign_risk_category(
            risk_tolerance, investment_goal, investment_horizon
        )

        allocations = _compute_allocations(
            risk_tolerance,
            investment_goal,
            investment_horizon,
            annual_income,
            rng,
        )

        records.append(
            {
                "Age": age,
                "Annual_Income": annual_income,
                "Monthly_Savings_Pct": monthly_savings_pct,
                "Risk_Tolerance": risk_tolerance,
                "Investment_Goal": investment_goal,
                "Investment_Horizon": investment_horizon,
                "Risk_Category": risk_category,
                **allocations,
            }
        )

    df = pd.DataFrame(records)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[data_generation] Saved {len(df)} samples → {output_path}")

    return df


# ---------------------------------------------------------------------------
# Stand-alone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = generate_dataset(output_path="data/investment_data.csv")
    print(df.head(10))
    print(f"\nDataset shape: {df.shape}")
    print(f"Risk category distribution:\n{df['Risk_Category'].value_counts()}")
    print(
        f"\nAllocation sums — min: {df[OUTPUT_COLUMNS].sum(axis=1).min():.2f}, "
        f"max: {df[OUTPUT_COLUMNS].sum(axis=1).max():.2f}"
    )
