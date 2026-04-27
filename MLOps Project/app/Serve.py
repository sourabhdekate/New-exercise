from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load('model.pkl')

class Features(BaseModel):
    age: float
    daily_screen_time_hours: float
    sleep_hours: float

@app.post("/predict")
def predict(data: Features):
    features = [data.age, data.daily_screen_time_hours, data.sleep_hours]
    prediction = model.predict([features])
    return {"addiction_level": prediction[0]}