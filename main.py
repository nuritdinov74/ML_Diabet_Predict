from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import uvicorn

diabet_app = FastAPI(title='Diabet Predict AI25')

model = joblib.load('diabet_model.pkl')
scaler = joblib.load('diabet_scaler.pkl')


class DiabetData(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

@diabet_app.post(path='/predict_diabet', response_model=dict)
async def predict_diabet(data: DiabetData):
    new_data = data.model_dump()
    features = list(new_data.values())
    scaled_data = scaler.transform([features])
    predict = int(model.predict(scaled_data)[0])
    return {'prediction': predict}


if __name__ == '__main__':
    uvicorn.run("main:diabet_app", host='127.0.0.1', port=8000, reload=True)
