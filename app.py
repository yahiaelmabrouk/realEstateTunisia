from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import os
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Property Price Predictor", description="Predict property prices in Tunisia")

# Setup templates and static files
templates = Jinja2Templates(directory="templates")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model and encoders
MODEL_PATH = "lightgbm_model.pkl"
ENCODERS_DIR = "encoders"

model = joblib.load(MODEL_PATH)

def load_encoders():
    encoders = {}
    for col in ['category', 'type', 'city', 'region']:
        path = os.path.join(ENCODERS_DIR, f'{col}_encoder.pkl')
        with open(path, 'rb') as f:
            encoders[col] = pickle.load(f)
    return encoders

encoders = load_encoders()


class PredictionRequest(BaseModel):
    room_count: float
    bathroom_count: float
    size: float
    category: str
    type: str
    city: str
    region: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the home page with the prediction form"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "categories": list(encoders['category'].classes_),
        "types": list(encoders['type'].classes_),
        "cities": list(encoders['city'].classes_),
        "regions": list(encoders['region'].classes_)
    })


@app.post("/predict")
async def predict(data: PredictionRequest):
    """Predict property price"""
    try:
        # Encode categorical features
        property_type = encoders['category'].transform([data.category])[0]
        type_enc = encoders['type'].transform([data.type])[0]
        city_enc = encoders['city'].transform([data.city])[0]
        region_enc = encoders['region'].transform([data.region])[0]
        
        # Prepare features
        features = pd.DataFrame({
            'room_count': [data.room_count],
            'bathroom_count': [data.bathroom_count],
            'size': [data.size],
            'Property_type': [property_type],
            'Type': [type_enc],
            'City': [city_enc],
            'Region': [region_enc]
        })
        
        # Predict
        log_price = model.predict(features)[0]
        price = np.expm1(log_price)
        
        return {
            "success": True,
            "predicted_price": round(price, 2),
            "formatted_price": f"{price:,.0f} TND"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/api/regions/{city}")
async def get_regions(city: str):
    """Get regions for a specific city (for dynamic filtering)"""
    # Return all regions - in a real app you'd filter by city
    return {"regions": list(encoders['region'].classes_)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
