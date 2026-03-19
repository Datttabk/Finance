"""
app.py
======
Streamlit web application for the AI-Based Personalized Investment
Recommendation System.

Features:
    - Clean, modern layout with custom CSS.
    - User-friendly form inputs (sliders, dropdowns).
    - Real-time prediction using trained Random Forest models.
    - Interactive Plotly pie chart for allocation visualisation.
    - Sample test cases for quick demos.

Usage:
    streamlit run app.py
"""

import os
import sys

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Ensure project root is on the path so local imports work when launched
# from any working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import ALLOCATION_LABELS, predict_allocation, validate_inputs  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

SAMPLE_PROFILES: list[dict] = [
    {
        "name": "🛡️ Conservative Saver",
        "age": 55,
        "income": 45000,
        "savings_pct": 40.0,
        "risk": "Low",
        "goal": "Short-term",
        "horizon": 3,
    },
    {
        "name": "⚖️ Balanced Investor",
        "age": 35,
        "income": 85000,
        "savings_pct": 25.0,
        "risk": "Medium",
        "goal": "Long-term",
        "horizon": 10,
    },
    {
        "name": "🚀 Aggressive Growth",
        "age": 28,
        "income": 120000,
        "savings_pct": 20.0,
        "risk": "High",
        "goal": "Wealth Growth",
        "horizon": 15,
    },
]

# Color palette for the pie chart
PIE_COLORS: list[str] = ["#4F8EF7", "#F7B731", "#FC5C65", "#26DE81"]


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Investment Recommender",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---------- General ---------- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* ---------- Header ---------- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #4F8EF7, #A78BFA, #F7B731);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #a0a0b8;
        font-size: 1.05rem;
    }

    /* ---------- Cards ---------- */
    .result-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1rem;
    }
    .result-card h3 {
        color: #e0e0f0;
        margin-top: 0;
    }

    .risk-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.03em;
    }
    .risk-conservative {
        background: linear-gradient(135deg, #26DE81, #20BF6B);
        color: #fff;
    }
    .risk-moderate {
        background: linear-gradient(135deg, #F7B731, #F5A623);
        color: #fff;
    }
    .risk-aggressive {
        background: linear-gradient(135deg, #FC5C65, #EB3B5A);
        color: #fff;
    }

    /* ---------- Allocation bars ---------- */
    .alloc-row {
        display: flex;
        align-items: center;
        margin-bottom: 0.6rem;
    }
    .alloc-label {
        width: 220px;
        color: #c0c0d8;
        font-size: 0.95rem;
    }
    .alloc-bar-bg {
        flex: 1;
        height: 22px;
        background: rgba(255,255,255,0.08);
        border-radius: 11px;
        overflow: hidden;
        margin-right: 10px;
    }
    .alloc-bar-fill {
        height: 100%;
        border-radius: 11px;
        transition: width 0.6s ease;
    }
    .alloc-value {
        width: 60px;
        text-align: right;
        color: #e0e0f0;
        font-weight: 600;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.85);
    }

    /* ---------- Profile pills ---------- */
    .profile-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Guard: check that models exist
# ---------------------------------------------------------------------------
def _models_exist() -> bool:
    required = [
        "rf_classifier.pkl",
        "rf_regressor.pkl",
        "label_encoders.pkl",
        "scaler.pkl",
        "risk_label_encoder.pkl",
    ]
    return all(
        os.path.isfile(os.path.join(MODELS_DIR, f)) for f in required
    )


# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------
def _render_sidebar() -> dict | None:
    """Render the sidebar form and return user inputs or *None* if not yet submitted."""
    with st.sidebar:
        st.markdown("## 📝 Your Profile")

        # Quick-fill sample profiles
        st.markdown("##### Quick-Fill Profiles")
        profile_cols = st.columns(len(SAMPLE_PROFILES))
        for idx, prof in enumerate(SAMPLE_PROFILES):
            if profile_cols[idx].button(prof["name"], key=f"prof_{idx}", use_container_width=True):
                st.session_state["age"] = prof["age"]
                st.session_state["income"] = prof["income"]
                st.session_state["savings_pct"] = prof["savings_pct"]
                st.session_state["risk"] = prof["risk"]
                st.session_state["goal"] = prof["goal"]
                st.session_state["horizon"] = prof["horizon"]

        st.markdown("---")

        age = st.slider(
            "Age",
            min_value=18,
            max_value=65,
            value=st.session_state.get("age", 30),
            key="age_slider",
        )
        annual_income = st.number_input(
            "Annual Income ($)",
            min_value=1_000,
            max_value=1_000_000,
            value=st.session_state.get("income", 60000),
            step=5_000,
            key="income_input",
        )
        monthly_savings_pct = st.slider(
            "Monthly Savings (%)",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.get("savings_pct", 20.0),
            step=1.0,
            key="savings_slider",
        )
        risk_tolerance = st.selectbox(
            "Risk Tolerance",
            options=["Low", "Medium", "High"],
            index=["Low", "Medium", "High"].index(
                st.session_state.get("risk", "Medium")
            ),
            key="risk_select",
        )
        investment_goal = st.selectbox(
            "Investment Goal",
            options=["Short-term", "Long-term", "Wealth Growth"],
            index=["Short-term", "Long-term", "Wealth Growth"].index(
                st.session_state.get("goal", "Long-term")
            ),
            key="goal_select",
        )
        investment_horizon = st.slider(
            "Investment Horizon (years)",
            min_value=1,
            max_value=30,
            value=st.session_state.get("horizon", 10),
            key="horizon_slider",
        )

        submitted = st.button("🔮  Get Recommendation", use_container_width=True, type="primary")

        if submitted:
            return {
                "age": age,
                "annual_income": annual_income,
                "monthly_savings_pct": monthly_savings_pct,
                "risk_tolerance": risk_tolerance,
                "investment_goal": investment_goal,
                "investment_horizon": investment_horizon,
            }
    return None


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
def _render_results(result: dict) -> None:
    """Display risk category, allocation bars and pie chart."""
    risk = result["risk_category"]
    allocs = result["allocations"]

    # ---- Risk category badge ----
    badge_class = {
        "Conservative": "risk-conservative",
        "Moderate": "risk-moderate",
        "Aggressive": "risk-aggressive",
    }.get(risk, "risk-moderate")

    st.markdown(
        f"""
        <div class="result-card" style="text-align:center;">
            <h3>Your Investor Profile</h3>
            <span class="risk-badge {badge_class}">{risk}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Two-column layout: bars + chart ----
    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Recommended Allocation")
        for label, color in zip(ALLOCATION_LABELS, PIE_COLORS):
            pct = allocs[label]
            bar_html = f"""
            <div class="alloc-row">
                <span class="alloc-label">{label}</span>
                <div class="alloc-bar-bg">
                    <div class="alloc-bar-fill" style="width:{pct}%; background:{color};"></div>
                </div>
                <span class="alloc-value">{pct:.1f}%</span>
            </div>
            """
            st.markdown(bar_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=list(allocs.keys()),
                    values=list(allocs.values()),
                    marker=dict(colors=PIE_COLORS),
                    hole=0.45,
                    textinfo="label+percent",
                    textfont=dict(size=13, color="#fff"),
                    hoverinfo="label+value",
                )
            ]
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(font=dict(color="#c0c0d8")),
            height=370,
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Application entry point."""
    # Header
    st.markdown(
        """
        <div class="main-header">
            <h1>💰 Investment Recommender</h1>
            <p>AI-powered personalised allocation using Random Forest models</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _models_exist():
        st.error(
            "⚠️ Trained models not found! Please run `python train.py` first "
            "to generate the models."
        )
        return

    inputs = _render_sidebar()

    if inputs is None:
        # Show landing instructions
        st.markdown(
            """
            <div class="result-card" style="text-align:center; margin-top:2rem;">
                <h3>👈 Fill in your profile and click <em>Get Recommendation</em></h3>
                <p style="color:#a0a0b8;">
                    Or use one of the <strong>Quick-Fill Profiles</strong> in the sidebar
                    for a sample prediction.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Validate
    errors = validate_inputs(
        inputs["age"],
        inputs["annual_income"],
        inputs["monthly_savings_pct"],
        inputs["risk_tolerance"],
        inputs["investment_goal"],
        inputs["investment_horizon"],
    )
    if errors:
        for err in errors:
            st.error(err)
        return

    # Predict
    with st.spinner("Computing your personalised allocation …"):
        result = predict_allocation(
            age=inputs["age"],
            annual_income=inputs["annual_income"],
            monthly_savings_pct=inputs["monthly_savings_pct"],
            risk_tolerance=inputs["risk_tolerance"],
            investment_goal=inputs["investment_goal"],
            investment_horizon=inputs["investment_horizon"],
            models_dir=MODELS_DIR,
        )

    _render_results(result)


if __name__ == "__main__":
    main()
