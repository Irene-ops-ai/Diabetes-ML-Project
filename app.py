import streamlit as st
import joblib
import numpy as np

# Load the model
model = joblib.load("diabetes_model.pkl")

st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details below:")

# Input fields

Glucose = st.number_input("Glucose", 0, 200)
BloodPressure = st.number_input("Blood Pressure", 0, 150)
SkinThickness = st.number_input("Skin Thickness", 0, 100)
Insulin = st.number_input("Insulin", 0, 900)
BMI = st.number_input("BMI", 0.0, 70.0)


if st.button("Predict"):
    data = np.array([[ Glucose, BloodPressure, SkinThickness, Insulin,
                      BMI]])
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("⚠️ The patient is likely to have diabetes.")
    else:
        st.success("✅ The patient is unlikely to have diabetes.")
