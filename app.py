import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("melting_point_K.pkl")

st.title("🔬 Melting Point Prediction App")
st.write("Enter the physical properties of the substance:")

# Input fields
molecular_weight = st.number_input("Molecular Weight", min_value=0.0)
boiling_point = st.number_input("Boiling Point (K)", min_value=0.0)
heat_of_fusion = st.number_input("Heat of Fusion", min_value=0.0)
heat_of_vaporization = st.number_input("Heat of Vaporization", min_value=0.0)
critical_temp = st.number_input("Critical Temperature (K)", min_value=0.0)
critical_pressure = st.number_input("Critical Pressure", min_value=0.0)
logP = st.number_input("logP", min_value=-10.0)

if st.button("Predict Melting Point"):
    features = np.array([[molecular_weight, boiling_point, heat_of_fusion,
                          heat_of_vaporization, critical_temp, critical_pressure, logP]])
    prediction = model.predict(features)[0]
    st.success(f"Predicted Melting Point: {prediction:.2f} K")
