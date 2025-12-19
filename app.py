"""
Nova Pay Fraud Detection System
A production-ready fraud detection application powered by Gradient Boosting + SHAP
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & STYLING
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Nova Pay | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional fintech aesthetic
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
        --primary: #0f172a;
        --secondary: #1e293b;
        --accent: #22d3ee;
        --accent-green: #10b981;
        --accent-red: #ef4444;
        --accent-orange: #f59e0b;
        --text-primary: #ffffff;
        --text-secondary: #cbd5e1;
        --gradient-start: #0f172a;
        --gradient-end: #1e3a5f;
    }
    
    .stApp {
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
    }
    
    .main-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #22d3ee, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }
    
    .sub-header {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text-secondary);
        text-align: center;
        font-size: 1.1rem;
        margin-top: 0.5rem;
        margin-bottom: 2rem;
        opacity: 0.9;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(34, 211, 238, 0.4);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
        color: var(--text-primary);
    }
    
    .metric-card:hover {
        border-color: rgba(34, 211, 238, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
    }
    
    .risk-badge-high {
        background: linear-gradient(135deg, #dc2626, #ef4444);
        color: #ffffff;
        padding: 0.6rem 1.8rem;
        border-radius: 50px;
        font-weight: 700;
        font-family: 'Space Grotesk', sans-serif;
        display: inline-block;
        animation: pulse-red 2s infinite;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.4);
    }
    
    .risk-badge-medium {
        background: linear-gradient(135deg, #d97706, #f59e0b);
        color: #ffffff;
        padding: 0.6rem 1.8rem;
        border-radius: 50px;
        font-weight: 700;
        font-family: 'Space Grotesk', sans-serif;
        display: inline-block;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.4);
    }
    
    .risk-badge-low {
        background: linear-gradient(135deg, #059669, #10b981);
        color: #ffffff;
        padding: 0.6rem 1.8rem;
        border-radius: 50px;
        font-weight: 700;
        font-family: 'Space Grotesk', sans-serif;
        display: inline-block;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.4);
    }
    
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
        50% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
    }
    
    .feature-importance-title {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text-primary);
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .stSelectbox > div > div {
        background-color: transparent !important;
        border: 1px solid rgba(34, 211, 238, 0.5);
        border-radius: 8px;
        color: var(--text-primary);
    }
    
    .stSelectbox label {
        color: #374151 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    
    .stNumberInput > div > div > input {
        background-color: transparent !important;
        border: 1px solid rgba(34, 211, 238, 0.5);
        border-radius: 8px;
        color: var(--text-primary) !important;
        font-weight: 500;
    }
    
    .stNumberInput label {
        color: #374151 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    
    .stSlider label {
        color: #374151 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    
    /* Make slider values more visible */
    .stSlider > div > div > div > div {
        color: var(--text-primary) !important;
        font-weight: 500;
    }
    
    /* Ensure input field backgrounds are transparent */
    div[data-testid="stSidebar"] .stSelectbox > div > div > div {
        background-color: transparent !important;
    }
    
    div[data-testid="stSidebar"] input[type="number"] {
        background-color: transparent !important;
    }
    
    div[data-testid="stSidebar"] select {
        background-color: transparent !important;
    }
    
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #22d3ee, #818cf8);
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 2px solid rgba(34, 211, 238, 0.3);
    }
    
    div[data-testid="stSidebar"] p, 
    div[data-testid="stSidebar"] label,
    div[data-testid="stSidebar"] .stMarkdown {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    
    div[data-testid="stSidebar"] strong {
        color: var(--text-primary) !important;
        font-weight: 700 !important;
        font-size: 1.05em;
    }
    
    /* Make sidebar labels light black, not too large */
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stNumberInput label,
    div[data-testid="stSidebar"] .stSlider label {
        color: #374151 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    
    /* Make section headers in sidebar bolder - deeper dark blue */
    div[data-testid="stSidebar"] .stMarkdown strong {
        color: #1e293b !important;
        font-weight: 800 !important;
        font-size: 1.15rem !important;
        letter-spacing: 0.02em;
        display: block;
        margin-bottom: 0.5rem;
        margin-top: 0.5rem;
    }
    
    /* Ensure all bold text in sidebar markdown is deep dark blue and bold */
    div[data-testid="stSidebar"] .stMarkdown p strong {
        color: #1e293b !important;
        font-weight: 800 !important;
        font-size: 1.15rem !important;
    }
    
    /* Override any conflicting rules for sidebar section headers */
    div[data-testid="stSidebar"] .stMarkdown p strong,
    div[data-testid="stSidebar"] .stMarkdown strong {
        color: #1e293b !important;
        font-weight: 800 !important;
    }
    
    .sidebar-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #22d3ee;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        text-shadow: 0 2px 4px rgba(34, 211, 238, 0.3);
    }
    
    .info-box {
        background: rgba(34, 211, 238, 0.15);
        border: 1px solid rgba(34, 211, 238, 0.5);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        color: var(--text-primary);
    }
    
    .decision-block {
        background: rgba(15, 23, 42, 0.95);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        border: 3px solid;
        margin: 1rem 0;
        color: var(--text-primary);
    }
    
    .decision-allow {
        border-color: #10b981;
        box-shadow: 0 0 40px rgba(16, 185, 129, 0.4);
        background: rgba(16, 185, 129, 0.1);
    }
    
    .decision-review {
        border-color: #f59e0b;
        box-shadow: 0 0 40px rgba(245, 158, 11, 0.4);
        background: rgba(245, 158, 11, 0.1);
    }
    
    .decision-block-fraud {
        border-color: #ef4444;
        box-shadow: 0 0 40px rgba(239, 68, 68, 0.5);
        background: rgba(239, 68, 68, 0.1);
    }
    
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin: 2rem 0;
    }
    
    .stat-item {
        background: rgba(30, 41, 59, 0.85);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(34, 211, 238, 0.3);
    }
    
    .stat-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 600;
        color: #22d3ee;
    }
    
    .stat-label {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text-secondary);
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.3), transparent);
        margin: 2rem 0;
    }

    .stButton > button {
        background: linear-gradient(135deg, #22d3ee, #818cf8);
        color: #0f172a;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 30px rgba(34, 211, 238, 0.3);
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: var(--text-secondary);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.85rem;
        border-top: 1px solid rgba(34, 211, 238, 0.2);
        margin-top: 3rem;
    }
    
    /* Improve text visibility in main content */
    .main .block-container {
        color: var(--text-primary);
    }
    
    .main h1, .main h2, .main h3, .main h4 {
        color: var(--text-primary);
    }
    
    .main p {
        color: var(--text-secondary);
    }
    
    /* Better visibility for markdown text */
    .stMarkdown {
        color: var(--text-primary);
    }
    
    .stMarkdown p {
        color: var(--text-secondary);
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL & THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    """Load the trained fraud detection model"""
    # Try both possible model file names
    model_path = Path("gradient_boosting_locked.joblib")
    if not model_path.exists():
        model_path = Path("gradient_boosting_fraud_model.pkl")
    
    if model_path.exists():
        return joblib.load(model_path)
    else:
        st.error("⚠️ Model file not found. Please ensure 'gradient_boosting_locked.joblib' or 'gradient_boosting_fraud_model.pkl' is in the app directory.")
        return None

# Decision threshold from training
BEST_THRESHOLD = 0.13

# Load model
model = load_model()


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def create_gauge_chart(probability):
    """Create a beautiful gauge chart for fraud probability"""
    # Determine color based on probability
    if probability >= 0.5:
        color = "#ef4444"  # Red
    elif probability >= BEST_THRESHOLD:
        color = "#f59e0b"  # Orange  
    else:
        color = "#10b981"  # Green
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={'suffix': '%', 'font': {'size': 48, 'color': 'white', 'family': 'Space Grotesk'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "rgba(255,255,255,0.3)",
                    'tickfont': {'color': 'rgba(255,255,255,0.6)', 'size': 12}},
            'bar': {'color': color, 'thickness': 0.8},
            'bgcolor': "rgba(30, 41, 59, 0.8)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, BEST_THRESHOLD * 100], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [BEST_THRESHOLD * 100, 50], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [50, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
            ],
            'threshold': {
                'line': {'color': "#22d3ee", 'width': 3},
                'thickness': 0.8,
                'value': BEST_THRESHOLD * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white', 'family': 'Space Grotesk'},
        height=280,
        margin=dict(l=30, r=30, t=30, b=30)
    )
    
    return fig


def create_shap_bar_chart(shap_values, feature_names, top_n=10):
    """Create a horizontal bar chart for SHAP values"""
    # Get feature importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_values
    })
    
    # Sort by absolute value and get top N
    importance_df['abs_shap'] = importance_df['shap_value'].abs()
    importance_df = importance_df.nlargest(top_n, 'abs_shap')
    importance_df = importance_df.sort_values('shap_value')
    
    # Create colors based on positive/negative
    colors = ['#ef4444' if x > 0 else '#10b981' for x in importance_df['shap_value']]
    
    fig = go.Figure(go.Bar(
        x=importance_df['shap_value'],
        y=importance_df['feature'],
        orientation='h',
        marker_color=colors,
        marker_line_color='rgba(255,255,255,0.2)',
        marker_line_width=1
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white', 'family': 'Space Grotesk', 'size': 12},
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(
            title="SHAP Value (Impact on Fraud Prediction)",
            gridcolor='rgba(255,255,255,0.1)',
            zerolinecolor='rgba(255,255,255,0.3)',
            title_font={'size': 12}
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.05)'
        ),
        title=dict(
            text="🔍 Feature Impact Analysis",
            font={'size': 16, 'color': '#22d3ee'},
            x=0.5
        )
    )
    
    return fig


def get_feature_names_from_preprocess(preprocess, X_df):
    """Extract feature names from the preprocessor"""
    feature_names = []
    for name, transformer, cols in preprocess.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            feature_names.extend(transformer.get_feature_names_out(cols))
        else:
            feature_names.extend(cols)
    return feature_names


def get_decision(probability, threshold=BEST_THRESHOLD):
    """Determine the decision based on probability"""
    if probability >= 0.5:
        return "🚫 BLOCK", "decision-block-fraud", "High confidence fraud detected. Transaction should be blocked immediately."
    elif probability >= threshold:
        return "⚠️ REVIEW", "decision-review", "Suspicious activity detected. Manual review recommended before approval."
    else:
        return "✅ ALLOW", "decision-allow", "Transaction appears legitimate. Safe to proceed."


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

# Header
st.markdown('<h1 class="main-header">🛡️ Nova Pay Fraud Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Transaction Risk Assessment • Real-Time Fraud Prevention</p>', unsafe_allow_html=True)

# Model status check
if model is None:
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR - Transaction Input
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="sidebar-title">📝 Transaction Details</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Financial Details
    st.markdown("**💰 Financial**")
    amount_usd = st.number_input("Amount (USD)", min_value=0.0, max_value=100000.0, value=500.0, step=10.0)
    fee = st.number_input("Fee (USD)", min_value=0.0, max_value=500.0, value=5.0, step=0.5)
    exchange_rate = st.number_input("Exchange Rate", min_value=0.01, max_value=1000.0, value=1.0, step=0.01)
    
    st.markdown("---")
    
    # Behavioral Signals
    st.markdown("**📊 Behavioral Signals**")
    txn_velocity_1h = st.slider("Transactions (1 Hour)", 0, 20, 1)
    txn_velocity_24h = st.slider("Transactions (24 Hours)", 0, 50, 3)
    
    st.markdown("---")
    
    # Risk Indicators
    st.markdown("**⚡ Risk Indicators**")
    ip_risk_score = st.slider("IP Risk Score", 0.0, 1.0, 0.2, 0.01)
    risk_score_internal = st.slider("Internal Risk Score", 0.0, 1.0, 0.3, 0.01)
    device_trust_score = st.slider("Device Trust Score", 0.0, 1.0, 0.7, 0.01)
    corridor_risk = st.slider("Corridor Risk", 0.0, 1.0, 0.1, 0.01)
    
    st.markdown("---")
    
    # Account Details
    st.markdown("**👤 Account Profile**")
    account_age_days = st.number_input("Account Age (Days)", min_value=0, max_value=3650, value=180)
    chargeback_history = st.number_input("Chargeback History", min_value=0, max_value=20, value=0)
    location_mismatch = st.selectbox("Location Mismatch", [0, 1], format_func=lambda x: "Yes" if x else "No")
    
    st.markdown("---")
    
    # Transaction Context
    st.markdown("**🌐 Transaction Context**")
    channel = st.selectbox("Channel", ["mobile", "web", "ATM"])
    home_country = st.selectbox("Home Country", ["US", "UK", "CA", "NG", "GH", "KE", "ZA", "IN", "PH", "MX"])
    dest_currency = st.selectbox("Destination Currency", ["USD", "GBP", "EUR", "NGN", "KES", "GHS", "ZAR", "INR", "PHP", "MXN"])
    kyc_tier = st.selectbox("KYC Tier", ["basic", "verified", "premium"])
    
    st.markdown("---")
    
    # Time Features
    st.markdown("**🕐 Time Context**")
    hour = st.slider("Hour of Day", 0, 23, 14)
    day_of_week = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    
    st.markdown("---")
    
    # Analyze Button
    analyze_clicked = st.button("🔍 Analyze Transaction", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────

# Create tabs
tab1, tab2, tab3 = st.tabs(["📊 Risk Analysis", "🔬 Model Insights", "ℹ️ About"])

with tab1:
    if analyze_clicked:
        # Prepare input data
        input_data = pd.DataFrame([{
            'amount_usd': amount_usd,
            'fee': fee,
            'exchange_rate_src_to_dest': exchange_rate,
            'txn_velocity_1h': txn_velocity_1h,
            'txn_velocity_24h': txn_velocity_24h,
            'ip_risk_score': ip_risk_score,
            'risk_score_internal': risk_score_internal,
            'device_trust_score': device_trust_score,
            'account_age_days': account_age_days,
            'chargeback_history_count': chargeback_history,
            'corridor_risk': corridor_risk,
            'hour': hour,
            'location_mismatch': location_mismatch,
            'day_of_week': day_of_week,
            'channel': channel,
            'home_country': home_country,
            'dest_currency': dest_currency,
            'kyc_tier': kyc_tier
        }])
        
        # Get prediction
        with st.spinner("🔄 Analyzing transaction..."):
            try:
                probability = model.predict_proba(input_data)[:, 1][0]
                decision, decision_class, decision_text = get_decision(probability)
                
                # Results Section
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("### 🎯 Fraud Probability")
                    gauge_fig = create_gauge_chart(probability)
                    st.plotly_chart(gauge_fig, use_container_width=True)
                    
                    # Threshold indicator
                    st.markdown(f"""
                    <div class="info-box">
                        <strong>Decision Threshold:</strong> {BEST_THRESHOLD * 100:.0f}%<br>
                        <small>Transactions above this threshold are flagged for review</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### ⚖️ Recommended Action")
                    
                    # Decision block
                    st.markdown(f"""
                    <div class="decision-block {decision_class}">
                        <h2 style="margin:0; font-family: 'Space Grotesk', sans-serif;">{decision}</h2>
                        <p style="margin-top: 1rem; color: rgba(255,255,255,0.8);">{decision_text}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Risk level badge
                    if probability >= 0.5:
                        badge_class = "risk-badge-high"
                        badge_text = "HIGH RISK"
                    elif probability >= BEST_THRESHOLD:
                        badge_class = "risk-badge-medium"
                        badge_text = "MEDIUM RISK"
                    else:
                        badge_class = "risk-badge-low"
                        badge_text = "LOW RISK"
                    
                    st.markdown(f"""
                    <div style="text-align: center; margin-top: 1.5rem;">
                        <span class="{badge_class}">{badge_text}</span>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # SHAP Explanation
                st.markdown("### 🔍 Why This Decision?")
                st.markdown("*Understanding what factors influenced the model's prediction*")
                
                try:
                    # Extract preprocessor and model
                    preprocess = model.named_steps["prep"]
                    gb_model = model.named_steps["model"]
                    
                    # Transform input data
                    X_transformed = preprocess.transform(input_data)
                    
                    # Get feature names
                    feature_names = get_feature_names_from_preprocess(preprocess, input_data)
                    
                    # Calculate SHAP values
                    explainer = shap.TreeExplainer(gb_model)
                    shap_values = explainer.shap_values(X_transformed)
                    
                    # Create and display SHAP chart
                    shap_fig = create_shap_bar_chart(shap_values[0], feature_names, top_n=12)
                    st.plotly_chart(shap_fig, use_container_width=True)
                    
                    # Key insights
                    st.markdown("""
                    <div class="info-box">
                        <strong>📖 How to Read This Chart:</strong><br>
                        • <span style="color: #ef4444;">Red bars</span> push prediction toward FRAUD<br>
                        • <span style="color: #10b981;">Green bars</span> push prediction toward LEGITIMATE<br>
                        • Longer bars = stronger influence on the decision
                    </div>
                    """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.warning(f"Could not generate SHAP explanation: {str(e)}")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.info("Please ensure all inputs are valid and the model is properly loaded.")
    
    else:
        # Welcome state
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem;">
            <h2 style="color: #22d3ee; font-family: 'Space Grotesk', sans-serif;">
                Welcome to Nova Pay Fraud Detection
            </h2>
            <p style="color: rgba(255,255,255,0.7); font-size: 1.1rem; max-width: 600px; margin: 1rem auto;">
                Enter transaction details in the sidebar and click <strong>Analyze Transaction</strong> 
                to get instant fraud risk assessment powered by advanced machine learning.
            </p>
            <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 3rem; flex-wrap: wrap;">
                <div class="stat-item" style="min-width: 150px;">
                    <div class="stat-value">94%</div>
                    <div class="stat-label">ROC-AUC Score</div>
                </div>
                <div class="stat-item" style="min-width: 150px;">
                    <div class="stat-value">82%</div>
                    <div class="stat-label">Fraud Recall</div>
                </div>
                <div class="stat-item" style="min-width: 150px;">
                    <div class="stat-value">79%</div>
                    <div class="stat-label">Precision</div>
                </div>
                <div class="stat-item" style="min-width: 150px;">
                    <div class="stat-value">&lt;50ms</div>
                    <div class="stat-label">Response Time</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


with tab2:
    st.markdown("### 🧠 Model Architecture")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #22d3ee; margin-bottom: 1rem;">Algorithm</h4>
            <p style="font-size: 1.5rem; font-weight: 600; color: white;">Gradient Boosting</p>
            <p style="color: rgba(255,255,255,0.6);">With SMOTE oversampling for class balance</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #22d3ee; margin-bottom: 1rem;">Training Data</h4>
            <p style="font-size: 1.5rem; font-weight: 600; color: white;">11,040 Transactions</p>
            <p style="color: rgba(255,255,255,0.6);">~9% fraud rate • Stratified sampling</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #22d3ee; margin-bottom: 1rem;">Decision Threshold</h4>
            <p style="font-size: 1.5rem; font-weight: 600; color: white;">13% (Optimized)</p>
            <p style="color: rgba(255,255,255,0.6);">Tuned for recall-first fraud detection</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #22d3ee; margin-bottom: 1rem;">Features Used</h4>
            <p style="font-size: 1.5rem; font-weight: 600; color: white;">18 Features</p>
            <p style="color: rgba(255,255,255,0.6);">Behavioral • Risk • Geographic • Temporal</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📈 Top Fraud Indicators")
    
    # Feature importance from the project
    feature_importance = pd.DataFrame({
        'Feature': [
            'Transaction Velocity (24h)', 'Transaction Velocity (1h)', 
            'Internal Risk Score', 'IP Risk Score', 'Chargeback History',
            'Location Mismatch', 'Device Trust Score', 'Corridor Risk',
            'Amount USD', 'Account Age'
        ],
        'Correlation': [0.75, 0.69, 0.66, 0.59, 0.58, 0.39, -0.35, 0.19, 0.12, -0.08]
    })
    
    fig = px.bar(
        feature_importance,
        x='Correlation',
        y='Feature',
        orientation='h',
        color='Correlation',
        color_continuous_scale=['#10b981', '#22d3ee', '#f59e0b', '#ef4444']
    )
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white', 'family': 'Space Grotesk'},
        height=400,
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)', title="Correlation with Fraud"),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        coloraxis_showscale=False,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)


with tab3:
    st.markdown("### 📖 About This System")
    
    st.markdown("""
    <div class="metric-card">
        <h4 style="color: #22d3ee;">Nova Pay Fraud Detection System</h4>
        <p style="color: rgba(255,255,255,0.8); line-height: 1.8;">
            This production-ready fraud detection system uses advanced machine learning to protect 
            Nova Pay's payment platform from fraudulent transactions. The system analyzes 18 features 
            across behavioral, risk, geographic, and temporal dimensions to provide real-time 
            fraud risk assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #10b981;">✅ Key Capabilities</h4>
            <ul style="color: rgba(255,255,255,0.8); line-height: 2;">
                <li>Real-time transaction scoring</li>
                <li>Explainable AI with SHAP</li>
                <li>Tiered decision support (Block/Review/Allow)</li>
                <li>High fraud recall (82%)</li>
                <li>Production-optimized threshold</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #f59e0b;">⚠️ Fraud Red Flags</h4>
            <ul style="color: rgba(255,255,255,0.8); line-height: 2;">
                <li>High transaction velocity</li>
                <li>Elevated IP risk score</li>
                <li>Location mismatch (IP ≠ Home)</li>
                <li>Low device trust score</li>
                <li>Prior chargeback history</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="metric-card">
        <h4 style="color: #818cf8;">🔬 Methodology</h4>
        <p style="color: rgba(255,255,255,0.8); line-height: 1.8;">
            The model was trained using a rigorous machine learning pipeline including:
        </p>
        <ol style="color: rgba(255,255,255,0.8); line-height: 2;">
            <li><strong>Data Cleaning & Validation</strong> — Removing duplicates, handling missing values</li>
            <li><strong>Feature Engineering</strong> — Creating behavioral and temporal features</li>
            <li><strong>Class Balancing</strong> — SMOTE oversampling for minority class</li>
            <li><strong>Model Selection</strong> — Comparing 7 algorithms, selecting Gradient Boosting</li>
            <li><strong>Threshold Optimization</strong> — Tuning for recall-first detection strategy</li>
            <li><strong>Explainability</strong> — SHAP values for transparent decision-making</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


# Footer
st.markdown("""
<div class="footer">
    <p>🛡️ Nova Pay Fraud Detection System • Powered by Machine Learning & SHAP</p>
    <p>Built with Streamlit • Model: Gradient Boosting Classifier</p>
</div>
""", unsafe_allow_html=True)

