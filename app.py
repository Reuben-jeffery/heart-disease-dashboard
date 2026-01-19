"""
Streamlit Dashboard for Heart Disease Prediction
------------------------------------------------
This app allows users to input patient health data and
predict the risk of heart disease using a trained model.
"""

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Load and preprocess dataset
# -------------------------------
@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})
    return df

df = load_data("Heart_Disease_Prediction.csv.csv")

# -------------------------------
# Train model
# -------------------------------
X = df.drop("Heart Disease", axis=1)
y = df["Heart Disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Heart Disease Prediction Dashboard")

st.sidebar.header("Patient Input")
inputs = {}
for col in X.columns:
    col_min = float(df[col].min())
    col_max = float(df[col].max())
    col_mean = float(df[col].mean())
    inputs[col] = st.sidebar.slider(col, col_min, col_max, col_mean)

input_df = pd.DataFrame([inputs])

# Scale input
input_scaled = scaler.transform(input_df)

# Prediction
pred = model.predict(input_scaled)[0]
proba = model.predict_proba(input_scaled)[0][1]

st.subheader("Prediction Result")
st.write("Heart Disease Risk: **Yes**" if pred == 1 else "Heart Disease Risk: **No**")
st.write(f"Risk Probability: {proba:.2f}")

# -------------------------------
# Dataset Overview
# -------------------------------
st.subheader("Dataset Overview")
st.bar_chart(df["Heart Disease"].value_counts())