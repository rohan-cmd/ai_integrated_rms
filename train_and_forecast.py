# train_and_forecast.py

import pandas as pd
import numpy as np
import joblib, os, warnings
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

DATA_CSV = "data/rms_data_2024.csv"
FORECAST_CSV = "rms_6mo_forecast.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def feature_engineering(df):
    df["Stay Date"] = pd.to_datetime(df["Stay Date"], format='mixed', dayfirst=True, errors='coerce')
    df = df.dropna(subset=["Stay Date"]).copy()
    df["month"] = df["Stay Date"].dt.month
    df["day"] = df["Stay Date"].dt.day
    df["weekday"] = df["Stay Date"].dt.weekday
    return df

def train_for_room(df_room, model_path):
    X = df_room[["month", "day", "weekday"]]
    y = df_room["ADR"]

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X, y)
    joblib.dump(model, model_path)
    return model

def build_future_rows(last_date):
    future = []
    for i in range(180):
        d = last_date + timedelta(days=i+1)
        future.append([d, d.month, d.day, d.weekday()])
    return pd.DataFrame(future, columns=["Stay Date", "month", "day", "weekday"])

df = pd.read_csv(DATA_CSV)
df = feature_engineering(df)

forecast_records = []

for (rt_name, rt_code), df_room in df.groupby(["Room Type Name", "Room Type Code"]):
    df_room = df_room.sort_values("Stay Date")
    model_path = os.path.join(MODEL_DIR, f"{rt_code}.joblib")

    model = train_for_room(df_room, model_path)

    last_date = df_room["Stay Date"].max()
    future_df = build_future_rows(last_date)

    preds = model.predict(future_df[["month", "day", "weekday"]])

    # confidence using variance between tree predictions
    all_tree_preds = np.array([tree.predict(future_df[["month", "day", "weekday"]]) for tree in model.estimators_])
    std_dev = all_tree_preds.std(axis=0)
    confidence = np.clip(1 - (std_dev / np.abs(preds + 1e-5)), 0, 1)

    for d, p, c in zip(future_df["Stay Date"], preds, confidence):
        forecast_records.append({
            "room_type_name": rt_name,
            "room_type_code": rt_code,
            "date": d.strftime("%Y-%m-%d"),
            "predicted_adr": round(float(p), 2),
            "confidence_score": round(float(c), 4)
        })

pd.DataFrame(forecast_records).to_csv(FORECAST_CSV, index=False)
print("Forecast generated and saved at:", FORECAST_CSV)