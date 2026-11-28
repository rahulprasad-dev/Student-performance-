"""Streamlit interface for the Student Performance Prediction project."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_performance_model.joblib"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Performance Predictor")
st.write(
    "Enter study and learning details to estimate an exam score. "
    "This is an educational machine-learning demo, not an official assessment."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Open a terminal in the project folder and run: `python train_model.py`")
    st.stop()

try:
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]
    model_name = artifact.get("model_name", "Trained model")
except (OSError, KeyError, ValueError) as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

st.caption(f"Model used: {model_name}")
st.subheader("Student details")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.slider("Study hours per day", 0.5, 8.0, 3.0, 0.5)
        attendance_pct = st.slider("Attendance (%)", 40, 100, 80)
        previous_score = st.slider("Previous exam score", 20, 100, 65)
        sleep_hours = st.slider("Sleep hours per day", 4.0, 10.0, 7.5, 0.5)
    with col2:
        assignment_completion_pct = st.slider("Assignments completed (%)", 0, 100, 75)
        internet_access_label = st.selectbox("Internet access", ["Yes", "No"])
        participation_score = st.slider("Class participation (0–10)", 0, 10, 6)
    submitted = st.form_submit_button("Predict exam score", type="primary")

if submitted:
    row = {
        "study_hours": study_hours,
        "attendance_pct": attendance_pct,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "assignment_completion_pct": assignment_completion_pct,
        "internet_access": 1 if internet_access_label == "Yes" else 0,
        "participation_score": participation_score,
    }
    input_df = pd.DataFrame([row], columns=features)
    prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, min(100.0, prediction))

    st.subheader("Prediction")
    st.metric("Estimated exam score", f"{prediction:.1f} / 100")
    if prediction >= 75:
        st.success("Estimated range: Strong performance")
    elif prediction >= 50:
        st.info("Estimated range: Moderate performance")
    else:
        st.warning("Estimated range: Needs improvement")
    st.caption("The prediction is an estimate. Actual results depend on many factors not included in this demo.")

with st.expander("About this project"):
    st.write(
        "The project trains Linear Regression and Random Forest regression models, "
        "compares their test-set MAE, RMSE and R², and saves the model with the lower MAE. "
        "The included data is synthetic and was created for practice."
    )
