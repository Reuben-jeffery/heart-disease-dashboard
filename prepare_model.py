"""
Baseline Model Training for Heart Disease Prediction
----------------------------------------------------
This script prepares the dataset, trains a logistic regression model,
and evaluates performance using classification metrics.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix 

def load_data(file_path: str) -> pd.DataFrame:
    """Load dataset and preprocess target GetColumn"""
    df = pd.read_csv(file_path)
    df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})
    return df

def prepare_features(df: pd.DataFrame):
    """Split dataset into features and target."""
    X = df.drop("Heart Disease", axis=1)
    y = df["Heart Disease"]
    return X, y

def train_baseline_model(X, y):
    """Train logistic regression baseline model."""
    # Split data
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    
    y_pred = model.predict(X_test_scaled)
    print("\n--- Confussion Matrix ---")
    print(confusion_matrix(y_test, y_pred))
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))

def main():
    file_path = "Heart_Disease_Prediction.csv.csv"
    df = load_data(file_path)
    X, y = prepare_features(df)
    train_baseline_model(X, y)
    
if __name__ == "__main__":
    main()