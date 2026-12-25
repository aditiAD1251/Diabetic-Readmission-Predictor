import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

st.set_page_config(page_title="Diabetic Readmission Predictor", page_icon="🏥", layout="centered")

MODEL_PATH = "diabetic_readmission_model.pkl"
DATA_PATH = "synthetic_diabetic_readmission.csv"

NUM_COLS = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses"
]
CAT_COLS = ["gender", "hba1c_result", "max_glu_serum", "insulin", "change_in_med", "diabetes_med"]

def generate_and_train():
    np.random.seed(42)
    n_samples = 2000

    age = np.random.randint(25, 90, size=n_samples)
    gender = np.random.choice(["Male", "Female"], size=n_samples, p=[0.48, 0.52])
    time_in_hospital = np.random.randint(1, 15, size=n_samples)
    num_lab_procedures = np.random.randint(10, 95, size=n_samples)
    num_procedures = np.random.randint(0, 7, size=n_samples)
    num_medications = np.random.randint(3, 35, size=n_samples)
    number_outpatient = np.random.poisson(0.5, size=n_samples)
    number_emergency = np.random.poisson(0.4, size=n_samples)
    number_inpatient = np.random.poisson(0.7, size=n_samples)
    number_diagnoses = np.random.randint(1, 10, size=n_samples)
    hba1c_result = np.random.choice(["Normal", ">7", ">8", "None"], size=n_samples, p=[0.20, 0.25, 0.30, 0.25])
    max_glu_serum = np.random.choice(["Normal", ">200", ">300", "None"], size=n_samples, p=[0.30, 0.20, 0.15, 0.35])
    insulin = np.random.choice(["No", "Steady", "Up", "Down"], size=n_samples, p=[0.40, 0.30, 0.15, 0.15])
    change_in_med = np.random.choice(["No", "Yes"], size=n_samples, p=[0.55, 0.45])
    diabetes_med = np.random.choice(["Yes", "No"], size=n_samples, p=[0.78, 0.22])

    raw_score = (
        0.03 * (age - 55)
        + 0.25 * (time_in_hospital - 7.5)
        + 0.025 * (num_lab_procedures - 50)
        + 0.09 * (num_medications - 18)
        + 0.75 * number_inpatient
        + 0.55 * number_emergency
        + 0.20 * number_outpatient
        + 0.25 * (number_diagnoses - 5)
        + np.where(hba1c_result == ">8", 1.3, np.where(hba1c_result == ">7", 0.6, np.where(hba1c_result == "Normal", -0.4, 0.0)))
        + np.where(max_glu_serum == ">300", 1.2, np.where(max_glu_serum == ">200", 0.5, np.where(max_glu_serum == "Normal", -0.3, 0.0)))
        + np.where(insulin == "Up", 0.85, np.where(insulin == "Down", 0.5, np.where(insulin == "No", -0.2, 0.0)))
        + np.where(change_in_med == "Yes", 0.55, -0.15)
        + np.where(diabetes_med == "Yes", 0.35, -0.15)
    )
    logit = raw_score - np.percentile(raw_score, 58) + np.random.normal(0, 0.35, size=n_samples)
    prob = 1 / (1 + np.exp(-logit))
    readmitted_30d = (prob >= 0.5).astype(int)

    df = pd.DataFrame({
        "age": age, "gender": gender, "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures, "num_procedures": num_procedures,
        "num_medications": num_medications, "number_outpatient": number_outpatient,
        "number_emergency": number_emergency, "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses, "hba1c_result": hba1c_result,
        "max_glu_serum": max_glu_serum, "insulin": insulin,
        "change_in_med": change_in_med, "diabetes_med": diabetes_med,
        "readmitted_30d": readmitted_30d
    })
    df.to_csv(DATA_PATH, index=False)

    X = df.drop(columns=["readmitted_30d"])
    y = df["readmitted_30d"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS)
    ])
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, MODEL_PATH)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    return pipe, metrics

@st.cache_resource
def load_or_train_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model, None
    except Exception:
        return generate_and_train()

model, metrics = load_or_train_model()

st.title("🏥 Diabetic Patient 30-Day Readmission Predictor")
st.markdown("Predicts whether a diabetic patient is likely to be readmitted within **30 days** of hospital discharge using **Logistic Regression**.")

if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

with st.form("prediction_form"):
    st.subheader("Patient Details & Hospital Stay")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=58)
        gender = st.selectbox("Gender", ["Male", "Female"])
        time_in_hospital = st.slider("Time in Hospital (days)", 1, 14, 5)
        num_lab_procedures = st.number_input("Number of Lab Procedures", 1, 120, 45)
        num_procedures = st.slider("Number of Procedures", 0, 6, 1)
        num_medications = st.number_input("Number of Medications", 1, 50, 15)
        number_diagnoses = st.slider("Number of Diagnoses", 1, 12, 6)
    with col2:
        number_outpatient = st.number_input("Outpatient Visits (past year)", 0, 20, 0)
        number_emergency = st.number_input("Emergency Visits (past year)", 0, 20, 0)
        number_inpatient = st.number_input("Inpatient Visits (past year)", 0, 20, 1)
        hba1c_result = st.selectbox("HbA1c Test Result", ["Normal", ">7", ">8", "None"])
        max_glu_serum = st.selectbox("Max Glucose Serum", ["Normal", ">200", ">300", "None"])
        insulin = st.selectbox("Insulin Dosage", ["No", "Steady", "Up", "Down"])
        change_in_med = st.selectbox("Change in Diabetes Medication?", ["No", "Yes"])
        diabetes_med = st.selectbox("Any Diabetes Medication Prescribed?", ["Yes", "No"])

    submitted = st.form_submit_button("Predict Readmission Risk")

if submitted:
    input_df = pd.DataFrame([{
        "age": age, "gender": gender, "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures, "num_procedures": num_procedures,
        "num_medications": num_medications, "number_outpatient": number_outpatient,
        "number_emergency": number_emergency, "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses, "hba1c_result": hba1c_result,
        "max_glu_serum": max_glu_serum, "insulin": insulin,
        "change_in_med": change_in_med, "diabetes_med": diabetes_med,
    }])

    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("Prediction Result")
    if pred == 1:
        st.error(f"⚠️ **High Risk of Readmission within 30 Days** (Probability: {prob:.2%})")
    else:
        st.success(f"✅ **Low Risk of Readmission within 30 Days** (Probability: {prob:.2%})")
    st.progress(prob)
