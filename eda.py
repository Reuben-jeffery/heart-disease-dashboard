"""
Exploratory Data Analysis (EDA) for Heart Disease Dataset
---------------------------------------------------------
This script loads the dataset, performs basic statistics,
and generates visualizations to understand feature distributions
and relationships with the target variable.
"""

import pandas as pd
import seaborn as sns  
import matplotlib.pyplot as plt    

def load_data(file_path: str) -> pd.DataFrame:
    """Load dataset and preprocess target column."""
    df = pd.read_csv(file_path)
    df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})
    return df


def basic_statistics(df: pd.DataFrame) -> None:
    """Print basic dataset statistics."""
    print("\n--- Dataset Overview ---")
    print(df.info())
    print("\n--- Summary Statistics ---")
    print(df.describe())
    print("\n--- Class Balance ---")
    print(df["Heart Disease"].value_counts())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())


def plot_visuals(df: pd.DataFrame) -> None:
    """Generate key visualizations for EDA."""
    sns.set(style="whitegrid")

    # Age distribution by heart disease status
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="Heart Disease", y="Age", data=df)
    plt.title("Age Distribution by Heart Disease Status")
    plt.tight_layout()
    plt.show()

    # Cholesterol distribution
    plt.figure(figsize=(6, 4))
    sns.histplot(df["Cholesterol"], bins=20, kde=True)
    plt.title("Cholesterol Distribution")
    plt.tight_layout()
    plt.show()

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def main():
    """Main execution for EDA."""
    file_path = "Heart_Disease_Prediction.csv.csv"
    df = load_data(file_path)
    basic_statistics(df)
    plot_visuals(df)


if __name__ == "__main__":
    main()
