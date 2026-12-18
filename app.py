from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "machine_failure_model.pkl"
DATA_PATH = ROOT / "data" / "raw" / "sample_machine_data.csv"

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")
st.title("⚙️ AI Machine Maintenance")
st.subheader("Predictive Failure Detection")
st.caption("A machine-learning demo for estimating machine-failure risk from sensor readings.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()
if model is None:
    st.warning("Model file not found. First run: `python train.py`")
    st.stop()

tab1, tab2 = st.tabs(["Single prediction", "Batch prediction"])
with tab1:
    st.markdown("### Enter machine sensor readings")
    c1, c2, c3 = st.columns(3)
    with c1:
        machine_id = st.selectbox("Machine ID", ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006"])
        air = st.number_input("Air temperature (°C)", 15.0, 50.0, 28.0)
    with c2:
        process = st.number_input("Process temperature (°C)", 20.0, 80.0, 42.0)
        rpm = st.number_input("Rotational speed (RPM)", 500, 3000, 1500)
    with c3:
        torque = st.number_input("Torque (Nm)", 1.0, 100.0, 40.0)
        wear = st.number_input("Tool wear (minutes)", 0, 500, 100)

    if st.button("Predict failure risk", type="primary"):
        row = pd.DataFrame([{
            "Machine_ID": machine_id,
            "Air_Temperature_C": air,
            "Process_Temperature_C": process,
            "Rotational_Speed_RPM": rpm,
            "Torque_Nm": torque,
            "Tool_Wear_Min": wear,
        }])
        # Match training-time feature engineering for a single new reading.
        row["Temperature_Difference_C"] = process - air
        for col in ["Air_Temperature_C", "Process_Temperature_C",
                    "Rotational_Speed_RPM", "Torque_Nm", "Tool_Wear_Min"]:
            row[f"{col}_Rolling_Baseline"] = row[col]
            row[f"{col}_Rolling_Deviation"] = 0.0
        probability = float(model.predict_proba(row)[0, 1])
        prediction = int(probability >= 0.5)
        st.metric("Estimated failure probability", f"{probability:.1%}")
        if prediction:
            st.error("Higher predicted failure risk — inspect the machine.")
        else:
            st.success("Lower predicted failure risk based on the supplied readings.")
        st.caption("This is a decision-support estimate, not a guarantee or safety certification.")

with tab2:
    st.markdown("### Upload a CSV for batch predictions")
    st.write("CSV must contain Machine_ID and the five sensor columns used in this demo.")
    uploaded = st.file_uploader("Upload sensor data CSV", type=["csv"])
    if uploaded:
        batch = pd.read_csv(uploaded)
        required = ["Machine_ID", "Air_Temperature_C", "Process_Temperature_C",
                    "Rotational_Speed_RPM", "Torque_Nm", "Tool_Wear_Min"]
        missing = [c for c in required if c not in batch.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            # Compute rolling features in chronological order if timestamps exist.
            from train import add_features
            featured = add_features(batch)
            X = featured.drop(columns=[c for c in ["Timestamp", "Machine_Failure"] if c in featured.columns])
            batch["Failure_Probability"] = model.predict_proba(X)[:, 1]
            batch["Predicted_Failure"] = (batch["Failure_Probability"] >= 0.5).astype(int)
            st.dataframe(batch, use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                batch.to_csv(index=False).encode("utf-8"),
                file_name="machine_failure_predictions.csv",
                mime="text/csv"
            )

st.divider()
st.caption("Portfolio demo. Validate on representative plant data before operational use.")
