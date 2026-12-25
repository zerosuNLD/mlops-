import time
import requests
import pandas as pd
from pathlib import Path

dataset_path = Path('data/train.csv')
if not dataset_path.exists():
    dataset_path = Path('train.csv')
df = pd.read_csv(dataset_path)
df = df.rename(columns={
    'id': 'CustomerID',
    'gender': 'Gender',
    'tenure': 'Tenure'
})
sample = df.sample(100, random_state = 99)

# Toggle this
USE_LOCAL = False

HEADERS = {"X-API-Key": "YOUR-API-KEY"}
if USE_LOCAL:
    URL = "http://localhost:8000/predict"
else:
    URL = "https://churn-prediction-mlops.onrender.com/predict"

for idx, (i, row) in enumerate(sample.iterrows()):
    payload = {
        "CustomerID": str(row['CustomerID']),
        "Gender": row['Gender'],
        "SeniorCitizen": int(row['SeniorCitizen']),
        "Partner": row['Partner'],
        "Dependents": row['Dependents'],
        "Tenure": int(row['Tenure']),
        "PhoneService": row['PhoneService'],
        "MultipleLines": row['MultipleLines'],
        "InternetService": row['InternetService'],
        "OnlineSecurity": row['OnlineSecurity'],
        "OnlineBackup": row['OnlineBackup'],
        "DeviceProtection": row['DeviceProtection'],
        "TechSupport": row['TechSupport'],
        "StreamingTV": row['StreamingTV'],
        "StreamingMovies": row['StreamingMovies'],
        "Contract": row['Contract'],
        "PaperlessBilling": row['PaperlessBilling'],
        "PaymentMethod": row['PaymentMethod'],
        "MonthlyCharges": float(row['MonthlyCharges']),
        "TotalCharges": float(row['TotalCharges'])
    }
    response = requests.post(URL, json = payload, headers = HEADERS)
    print(f"Request {idx+1}/100: {response.status_code} — {response.json()}")
    time.sleep(7)
