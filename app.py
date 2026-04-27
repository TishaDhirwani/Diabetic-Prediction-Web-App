import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.title("🩺 Diabetes Prediction Web App")

# Load dataset
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
data = pd.read_csv(url)

# ===== 📊 BAR GRAPH =====
st.subheader("📊 Average Health Metrics")

avg_values = data.mean()

plt.figure()
plt.bar(avg_values.index[:-1], avg_values.values[:-1])  # exclude Outcome
plt.xticks(rotation=45)
plt.xlabel("Features")
plt.ylabel("Average Value")
plt.title("Average Values of Health Parameters")

st.pyplot(plt)

# ===== MODEL =====
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

st.subheader("Enter Patient Details")

preg = st.number_input("Number of Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 300)
bp = st.number_input("Blood Pressure", 0, 200)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin Level", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

if st.button("Predict"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ The Person is Diabetic")
    else:
        st.success("✅ The Person is NOT Diabetic")