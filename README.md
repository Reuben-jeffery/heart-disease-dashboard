# Heart Disease Prediction Dashboard

An interactive **Streamlit dashboard** for predicting heart disease risk using machine learning.  
This project demonstrates end‑to‑end data science workflow: data preprocessing, model training, evaluation, and deployment.

---

## 🚀 Features
- **Interactive Prediction**: Adjust patient health parameters with sliders to get instant predictions.
- **Risk Probability**: Displays the likelihood of heart disease presence.
- **Model Evaluation**: Shows accuracy and confusion matrix for transparency.
- **Feature Importance**: Highlights which health factors influence predictions most.
- **Dataset Overview**: Visualizes class balance in the dataset.

---

## 📂 Project Structure

heart_disease_project/ │ ├── app_modest.py          # Streamlit dashboard (modest edition) ├── heart_model.pkl        # Tuned RandomForest model ├── scaler.pkl             # Scaler for preprocessing ├── save_model.py          # Script to train & save tuned model ├── tune_model.py          # Hyperparameter tuning script ├── Heart_Disease_Prediction.csv.csv  # Dataset ├── requirements.txt       # Python dependencies └── README.md              # Project documentation


---

## ⚙️ Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/<your-username>/heart-disease-dashboard.git
cd heart-disease-dashboard
pip install -r requirements.txt

Usage
Run the Streamlit app locally:

streamlit run app_modest.py

The app will open in your browser at http://localhost:8501.

Dataset

The dataset contains patient health records with features such as:
- Age
- Cholesterol
- Maximum Heart Rate
- Blood Pressure
- And more…
Target column:
- Absence → 0
- Presence → 1

Model
- Algorithm: RandomForestClassifier
- Optimization: Hyperparameter tuning with cross‑validation
- Performance: Accuracy and confusion matrix displayed in the app

Deployment

This project is designed for deployment on Streamlit Cloud.
After pushing to GitHub, connect your repo to Streamlit Cloud and deploy app_modest.py.

Author
- CodeRonin
- Location: Anambra State, Nigeria
- Project built with Python, scikit‑learn, and Streamlit




