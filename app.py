import streamlit as st
import pickle
import pandas as pd

# Load saved files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
le_city = pickle.load(open("le_city.pkl", "rb"))
le_state = pickle.load(open("le_state.pkl", "rb"))

# Title
st.title("⛽ Fuel Price Prediction App")

st.write("Enter details to predict petrol price")

# User Inputs
city = st.selectbox("Select City", le_city.classes_)
state = st.selectbox("Select State", le_state.classes_)

day = st.slider("Day", 1, 31, 15)
month = st.slider("Month", 1, 12, 6)
year = st.slider("Year", 2000, 2030, 2022)

# Predict Button
if st.button("Predict Price"):

    # Encode inputs
    city_enc = le_city.transform([city])[0]
    state_enc = le_state.transform([state])[0]

    # Create DataFrame
    input_data = pd.DataFrame([[city_enc, state_enc, day, month, year]],
                              columns=['city', 'state', 'day', 'month', 'year'])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Output
    st.success(f"💰 Predicted Petrol Price: ₹ {round(prediction[0], 2)}")