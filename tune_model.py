"""
Model Tuning for Heart Disease Prediction
-----------------------------------------
This script applies cross-validation and hyperparameter tuning
to improve the RandomForest model.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})
    df = df.dropna(subset=["Heart Disease"])
    return df

def tune_model(df: pd.DataFrame):
    X = df.drop("Heart Disease", axis=1)
    y = df["Heart Disease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define parameter grid
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    # Cross-validation setup
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Grid search
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train_scaled, y_train)

    print("Best Parameters:", grid_search.best_params_)
    print("Best CV Accuracy:", grid_search.best_score_)

    # Evaluate on test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_scaled)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))

def main():
    df = load_data("Heart_Disease_Prediction.csv.csv")
    tune_model(df)

if __name__ == "__main__":
    main()