import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="MindTrack AI Student Growth System", layout="centered")

st.title("MindTrack AI Student Growth System")
st.subheader("Student Job Crack Prediction App")
# -----------------------------
# Load model and feature list
# -----------------------------
model = joblib.load("rf_model.pkl")
feature_cols = joblib.load("features.pkl")

# Debug check
st.write("Model expects features:", model.n_features_in_)
st.write("Loaded feature count:", len(feature_cols))

# -----------------------------
# User input
# -----------------------------
study_hours_per_day = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.1
)

consistency_score = st.number_input(
    "Consistency Score",
    min_value=0.0,
    max_value=1.0,
    value=0.70,
    step=0.01
)

revision_count = st.number_input(
    "Revision Count",
    min_value=0,
    max_value=20,
    value=3,
    step=1
)

test_scores = st.number_input(
    "Test Scores",
    min_value=0.0,
    max_value=100.0,
    value=60.0,
    step=0.1
)

distractions_hours = st.number_input(
    "Distractions Hours",
    min_value=0.0,
    max_value=24.0,
    value=2.0,
    step=0.1
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.1
)

stress_level = st.number_input(
    "Stress Level",
    min_value=0.0,
    max_value=10.0,
    value=5.0,
    step=0.1
)

# -----------------------------
# Smart feature engineering
# -----------------------------
efficiency_score = study_hours_per_day / (distractions_hours + 1)
mental_score = sleep_hours / (stress_level + 1)
study_consistency = study_hours_per_day * consistency_score
stress_impact = stress_level * distractions_hours

# -----------------------------
# Input dataframe
# -----------------------------
user_input = {
    "study_hours_per_day": study_hours_per_day,
    "consistency_score": consistency_score,
    "revision_count": revision_count,
    "test_scores": test_scores,
    "efficiency_score": efficiency_score,
    "mental_score": mental_score,
    "study_consistency": study_consistency,
    "stress_impact": stress_impact
}

input_data = pd.DataFrame([user_input])

# Ensure exact feature order
input_data = input_data.reindex(columns=feature_cols, fill_value=0)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Job Crack"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("## Prediction Result")

    if prediction == 1:
        st.success("YES - Student may crack the job interview.")
    else:
        st.error("NO - Student may not crack the job interview.")

    st.info(f"Confidence Score: {probability:.2f}")

    st.markdown("## Calculated Smart Features")
    st.write(f"Efficiency Score: {efficiency_score:.4f}")
    st.write(f"Mental Score: {mental_score:.4f}")
    st.write(f"Study Consistency: {study_consistency:.4f}")
    st.write(f"Stress Impact: {stress_impact:.4f}")