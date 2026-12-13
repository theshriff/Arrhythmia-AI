
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="CardioSense AI",
    page_icon="❤️",
    layout="wide"
)

model = joblib.load("models/arrhythmia_model.pkl")
features = joblib.load("models/top_features.pkl")

labels = {
    "t_wave_inversion": "T-Wave Inversion",
    "qt_interval": "QT Interval",
    "lf_hf_ratio": "LF / HF Ratio",
    "p_wave_amplitude": "P-Wave Amplitude",
    "hemoglobin": "Hemoglobin"
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 5% 0%, #12313b 0%, transparent 35%),
        radial-gradient(circle at 95% 10%, #351b2c 0%, transparent 30%),
        #080f1c;
    color: #edf5fa;
    font-family: Inter, sans-serif;
}

.block-container {
    max-width: 1050px;
    padding-top: 3rem;
}

header {visibility: hidden;}

.hero {
    padding: 38px;
    border-radius: 24px;
    background: linear-gradient(120deg, #102d39, #152033, #281b31);
    border: 1px solid #28505b;
    margin-bottom: 30px;
}

.eyebrow {
    color: #40dfca;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 800;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #f5fbff;
    margin: 12px 0;
}

.hero p {
    color: #a4b8c7;
    font-size: 14px;
}

.panel {
    background: rgba(18, 31, 48, .85);
    border: 1px solid rgba(130, 170, 190, .18);
    border-radius: 20px;
    padding: 26px;
}

.stNumberInput label {
    color: #b9cbd8 !important;
    font-weight: 600 !important;
}

.stNumberInput input {
    background: #0b1927 !important;
    color: white !important;
    border: 1px solid #294457 !important;
    border-radius: 10px !important;
}

.stButton button {
    background: linear-gradient(100deg, #00bda9, #42dfca);
    color: #07151c;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-weight: 800;
    width: 100%;
}

.result {
    border-radius: 18px;
    padding: 28px;
    margin-top: 25px;
    text-align: center;
}

.positive {
    background: #351c2b;
    border: 1px solid #e85d78;
}

.negative {
    background: #102f31;
    border: 1px solid #32cdbb;
}

.footer {
    color: #718797;
    text-align: center;
    font-size: 11px;
    margin-top: 45px;
}
</style>

<div class="hero">
    <div class="eyebrow">CARDIOVASCULAR INTELLIGENCE</div>
    <h1>♥ CardioSense AI</h1>
    <p>Machine Learning Powered Arrhythmia Prediction</p>
</div>
""", unsafe_allow_html=True)

st.markdown("## Patient Analysis")
st.caption("Enter the five selected clinical features to generate a prediction.")

with st.form("prediction"):
    col1, col2 = st.columns(2)
    values = {}

    for i, feature in enumerate(features):
        with (col1 if i % 2 == 0 else col2):
            values[feature] = st.number_input(
                labels.get(feature, feature),
                value=0.0,
                format="%.4f"
            )

    submitted = st.form_submit_button("♥  ANALYZE HEART RHYTHM")

if submitted:
    input_data = pd.DataFrame([values], columns=features)
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.markdown("""
        <div class="result positive">
            <h2 style="color:#ff7186;">Arrhythmia Detected</h2>
            <p style="color:#d2b4be;">Model prediction: Class 1</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result negative">
            <h2 style="color:#42dfca;">No Arrhythmia Detected</h2>
            <p style="color:#a7d2ca;">Model prediction: Class 0</p>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Research prototype only. Not intended for medical diagnosis.")

st.markdown("""
<div class="footer">
CARDIOSENSE AI · MACHINE LEARNING RESEARCH PROJECT · 2026
</div>
""", unsafe_allow_html=True)
