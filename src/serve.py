from fastapi import FastAPI, Request
import pandas as pd
import time
from src.data.data_processor import DataProcessor
from src.models.trainer import ModelTrainer
from src.utils.logger import default_logger as logger
import joblib

app = FastAPI()

preprocessor = DataProcessor()
preprocessor.load_preprocessors()
trainer = ModelTrainer()
best_model = joblib.load("models/best_model.pkl")

@app.post("/predict")
async def predict(request: Request):
    start_time = time.time()
    data = await request.json()
    logger.info(f"Received prediction request: {data}")

    df = pd.DataFrame([data])
    X = preprocessor.transform(df)
    prediction = best_model.predict(X)[0]

    latency = time.time() - start_time
    logger.info({
        "event": "prediction",
        "input": data,
        "prediction": prediction,
        "latency": latency
    })

    return {"prediction": prediction, "latency": latency}