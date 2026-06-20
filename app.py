from pathlib import Path

import pandas as pd
import joblib
import streamlit as st

# Resolve paths relative to this script's location, not the working directory.
# This is what actually fixes "FileNotFoundError" caused by CWD mismatches.
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = BASE_DIR / "hotel_pipeline.pkl"
FEATURES_PATH = BASE_DIR / "features.pkl"


@st.cache_resource
def load_artifacts():
    if not PIPELINE_PATH.exists() or not FEATURES_PATH.exists():
        missing = [p.name for p in (PIPELINE_PATH, FEATURES_PATH) if not p.exists()]
        st.error(
            f"Missing file(s): {', '.join(missing)}.\n\n"
            "These files must exist in your GitHub repo (not just locally) for "
            "Streamlit Cloud to find them. Common causes:\n"
            "- The file was never committed/pushed to GitHub\n"
            "- It's listed in .gitignore\n"
            "- It's over GitHub's 100MB size limit and the push was rejected\n\n"
            "Run `git ls-files | grep pkl` locally to confirm it's tracked, "
            "and `ls -lh *.pkl` to check the size."
        )
        st.stop()
    pipeline = joblib.load(PIPELINE_PATH)
    features = joblib.load(FEATURES_PATH)
    return pipeline, features


pipeline, features = load_artifacts()

st.set_page_config(page_title="Hotel Booking Prediction")
st.title("🏨 Hotel Booking Cancellation Prediction")

user_input = {}

for feature in features:

    if feature == "hotel":
        user_input[feature] = st.selectbox("Hotel", ["Resort Hotel", "City Hotel"])

    elif feature == "market_segment":
        user_input[feature] = st.selectbox(
            "Market Segment",
            ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]
        )

    elif feature == "deposit_type":
        user_input[feature] = st.selectbox(
            "Deposit Type", ["No Deposit", "Refundable", "Non Refund"]
        )

    elif feature == "customer_type":
        user_input[feature] = st.selectbox(
            "Customer Type", ["Transient", "Contract", "Transient-Party", "Group"]
        )

    elif feature == "reserved_room_type":
        user_input[feature] = st.selectbox(
            "Reserved Room Type", ["A", "B", "C", "D", "E", "F", "G"]
        )

    elif feature == "assigned_room_type":
        user_input[feature] = st.selectbox(
            "Assigned Room Type", ["A", "B", "C", "D", "E", "F", "G"]
        )

    elif feature == "arrival_date_month":
        user_input[feature] = st.selectbox(
            "Arrival Month",
            ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
        )

    elif feature == "country":
        user_input[feature] = st.text_input("Country", "PRT")

    elif feature == "lead_time":
        user_input[feature] = st.number_input(
            "Lead Time (days before arrival)", min_value=0, value=30, step=10
        )

    elif feature == "previous_cancellations":
        user_input[feature] = st.number_input(
            "Number of Previous Cancellations", min_value=0, value=0, step=1
        )

    elif feature == "adr":
        user_input[feature] = st.number_input(
            "ADR (Average Daily Rate)", min_value=0, value=100, step=100
        )

    else:
        user_input[feature] = st.number_input(feature, value=0.0)

if st.button("Predict"):
    input_df = pd.DataFrame([user_input])
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0]

    if prediction == 1:
        st.error(f"⚠️ Booking likely to be Cancelled ({probability[1]:.2%})")
    else:
        st.success(f"✅ Booking likely NOT to be Cancelled ({probability[0]:.2%})")