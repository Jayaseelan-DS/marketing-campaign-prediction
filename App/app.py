
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Campaign Performance Predictor", layout="wide")

# Project root = the folder above App/, so paths work from anywhere
BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_models():
    revenue_model = joblib.load(BASE_DIR / "Models" / "revenue_model.pkl")
    profit_model = joblib.load(BASE_DIR / "Models" / "profit_model.pkl")
    channel_enc = joblib.load(BASE_DIR / "Models" / "channel_encoder.pkl")
    return revenue_model, profit_model, channel_enc


revenue_model, profit_model, channel_enc = load_models()

st.title("Marketing Campaign Performance Predictor")
st.write("Enter the campaign details below to predict Revenue and Profit or Loss.")

# ---------------- Input form ----------------
st.subheader("Enter campaign details")

col1, col2, col3 = st.columns(3)

with col1:
    brand = st.selectbox("Brand", ["Nykaa", "Purplle", "Tira"])
    campaign_type = st.selectbox(
        "Campaign Type", ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"])
    target_audience = st.selectbox(
        "Target Audience",
        ["College Students", "Premium Shoppers", "Tier 2 City Customers",
         "Working Women", "Youth"])
    language = st.selectbox("Language", ["Bengali", "English", "Hindi", "Tamil"])
    customer_segment = st.selectbox(
        "Customer Segment",
        ["College Students", "Premium Shoppers", "Tier 2 City Customers",
         "Working Women", "Youth"])

with col2:
    duration = st.number_input("Duration (days)", min_value=1, max_value=60, value=15)
    impressions = st.number_input("Impressions", min_value=0, value=50000, step=1000)
    clicks = st.number_input("Clicks", min_value=0, value=5000, step=100)
    leads = st.number_input("Leads", min_value=0, value=2000, step=100)
    conversions = st.number_input("Conversions", min_value=1, value=1000, step=50)

with col3:
    acquisition_cost = st.number_input(
        "Acquisition Cost (per conversion)", min_value=1.0, value=200.0, step=10.0)
    engagement_score = st.number_input(
        "Engagement Score", min_value=0.0, value=10.0, step=0.5)
    campaign_date = st.date_input("Campaign Date")
    channels = st.multiselect(
        "Channels Used", list(channel_enc.classes_),
        default=[channel_enc.classes_[0]])

st.divider()

# ---------------- Prediction ----------------
if st.button("Predict", type="primary"):

    # 1) Channel columns (same order as training)
    channel_matrix = channel_enc.transform([channels])
    channel_row = {"Channel_" + c: int(v)
                   for c, v in zip(channel_enc.classes_, channel_matrix[0])}

    # 2) Build one row with the same column names as training
    total_cost = acquisition_cost * conversions

    row = {
        "Duration": duration,
        "Impressions": impressions,
        "Clicks": clicks,
        "Leads": leads,
        "Conversions": conversions,
        "Acquisition_Cost": acquisition_cost,
        "Total_Cost": total_cost,
        "Engagement_Score": engagement_score,
        "Month": campaign_date.month,
        "Day_of_Week": campaign_date.weekday(),
        "Brand": brand,
        "Campaign_Type": campaign_type,
        "Target_Audience": target_audience,
        "Language": language,
        "Customer_Segment": customer_segment,
    }
    row.update(channel_row)
    input_df = pd.DataFrame([row])

    # 3) Predictions
    revenue_pred = max(float(revenue_model.predict(input_df)[0]), 0)
    profit_pred = int(profit_model.predict(input_df)[0])
    profit_prob = float(profit_model.predict_proba(input_df)[0][1])

    # 4) Show results
    st.subheader("Prediction results")
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Revenue", f"₹ {revenue_pred:,.0f}")
    r2.metric("Total Cost", f"₹ {total_cost:,.0f}")
    r3.metric("Profit probability", f"{profit_prob:.0%}")

    if profit_pred == 1:
        st.success("Predicted outcome: PROFIT")
    else:
        st.error("Predicted outcome: LOSS")

    # 5) Charts
    st.subheader("Visual summary")
    c1, c2 = st.columns(2)

    funnel_fig = go.Figure(go.Funnel(
        y=["Impressions", "Clicks", "Leads", "Conversions"],
        x=[impressions, clicks, leads, conversions]
    ))
    funnel_fig.update_layout(title="Campaign funnel (your inputs)", height=380)
    c1.plotly_chart(funnel_fig, width="stretch")

    bar_fig = go.Figure(go.Bar(
        x=["Total Cost", "Predicted Revenue"],
        y=[total_cost, revenue_pred],
        marker_color=["#d9534f", "#5cb85c"]
    ))
    bar_fig.update_layout(title="Cost vs predicted revenue", height=380)
    c2.plotly_chart(bar_fig, width="stretch")