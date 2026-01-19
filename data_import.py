import pandas as pd

df = pd.read_csv("Heart_Disease_Prediction.csv.csv")

print("Head:")
print(df.head(), "\n")

print("Info:")
print(df.info(), "\n")

print("Columns:")
print(df.columns.tolist(), "\n")

df["Heart Disease"] = df["Heart Disease"].map({"Absence": 0, "Presence": 1})

print("Target unique values:")
print(df["Heart Disease"].unique())