import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("model.pkl")

# Title
st.title("🌸 Iris Flower Prediction App")

st.write("Enter flower measurements below:")

# Inputs
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict"):

    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    prediction = model.predict(data)[0]

    classes = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"Predicted Flower Type: {classes[prediction]}")