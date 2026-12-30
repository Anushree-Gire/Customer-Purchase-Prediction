
import streamlit as st
import joblib
import pandas as pd

model = joblib.load("ml_model.pkl")

st.title("Customer Purchase Prediction")
st.write("Predict whether a customer will purchase a product.")

gender = st.selectbox("Select Gender", ["Female", "Male"])

age = st.number_input(
    "Enter Age", min_value=18, max_value=100, value=25
)

salary = st.number_input(
    "Enter Estimated Salary", min_value=0, value=50000
)

if st.button("Predict"):

    gender_encoded = 0 if gender == "Female" else 1

    input_data = pd.DataFrame(
        [[gender_encoded, age, salary]],
        columns=["Gender", "Age", "EstimatedSalary"]
    )

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Customer is likely to purchase!")
    else:
        st.info("Customer is unlikely to purchase.")
