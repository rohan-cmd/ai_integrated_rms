# app.py
from flask import Flask, jsonify, send_file, request
import pandas as pd
import os, subprocess, threading

DATA_CSV = "data/rms_data_2024.csv"
FORECAST_CSV = "rms_6mo_forecast.csv"
RETRAIN_SCRIPT = "train_and_forecast.py"

app = Flask(__name__)

def run_training_async():
    subprocess.call(["python", RETRAIN_SCRIPT])

@app.route("/", methods=["GET"])
def home():
    return {"message": "RMS Forecast API. Use GET /predict to retrieve 6-month forecast."}

@app.route("/predict", methods=["GET"])
def predict():
    if not os.path.exists(FORECAST_CSV):
        threading.Thread(target=run_training_async).start()
        return {"status": "training_started", "message": "Model is being trained. Try again in a minute."}, 202

    try:
        df = pd.read_csv(FORECAST_CSV)
    except Exception:
        threading.Thread(target=run_training_async).start()
        return {"status": "retraining_due_to_bad_file"}, 500

    return jsonify(df.to_dict(orient="records"))

@app.route("/download", methods=["GET"])
def download_csv():
    if not os.path.exists(FORECAST_CSV):
        return {"error": "Forecast not found."}, 404
    return send_file(FORECAST_CSV, as_attachment=True)

@app.route("/retrain", methods=["POST"])
def retrain():
    threading.Thread(target=run_training_async).start()
    return {"status": "training_started"}

# Auto train if data CSV updated
if os.path.exists(FORECAST_CSV):
    if os.path.getmtime(DATA_CSV) > os.path.getmtime(FORECAST_CSV):
        threading.Thread(target=run_training_async).start()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)