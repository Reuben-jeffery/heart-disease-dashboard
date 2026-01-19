import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# -------------------------------
# Load and preprocess dataset
# -------------------------------
@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})
    df = df.dropna(subset=["Heart Disease"])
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
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Heart Disease Prediction Dashboard (Modest Edition)")

# Sidebar inputs
st.sidebar.header("Patient Input")
inputs = {}
for col in X.columns:
    col_min, col_max, col_mean = float(df[col].min()), float(df[col].max()), float(df[col].mean())
    inputs[col] = st.sidebar.slider(col, col_min, col_max, col_mean)

input_df = pd.DataFrame([inputs])
input_scaled = scaler.transform(input_df)

# -------------------------------
# Prediction section
# -------------------------------
st.subheader("Prediction Result")
pred = model.predict(input_scaled)[0]
proba = model.predict_proba(input_scaled)[0]
risk_prob = proba[1] if len(proba) > 1 else 0.0

st.write("Heart Disease Risk: **Yes**" if pred == 1 else "Heart Disease Risk: **No**")
st.write(f"Risk Probability: {risk_prob:.2f}")

# -------------------------------
# Evaluation section
# -------------------------------
st.subheader("Model Evaluation")

accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
st.metric("Model Accuracy", f"{accuracy:.2f}")

cm = confusion_matrix(y_test, model.predict(X_test_scaled), labels=[0, 1])
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1], yticklabels=[0,1], ax=ax_cm)
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
ax_cm.set_title("Confusion Matrix")
st.pyplot(fig_cm)

# -------------------------------
# Feature Importance
# -------------------------------
st.subheader("Feature Importance")
importances = model.feature_importances_
importance_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values(by="Importance", ascending=False)

fig_imp, ax_imp = plt.subplots(figsize=(8,6))
sns.barplot(x="Importance", y="Feature", data=importance_df, ax=ax_imp)
ax_imp.set_title("Feature Importance")
st.pyplot(fig_imp)

# -------------------------------
# Dataset Overview
# -------------------------------
st.subheader("Dataset Overview")
st.bar_chart(df["Heart Disease"].value_counts())