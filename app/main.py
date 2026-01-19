# app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os

app = FastAPI(title="Loan Default Prediction API", 
              description="API for predicting loan default risk",
              version="1.0.0")

# Global model cache (lazy load)
model = None
feature_info = None

def load_model():
    """Lazy load model only when needed"""
    global model, feature_info
    if model is None:
        try:
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'improved_model.pkl')
            feature_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'feature_info.pkl')
            model = joblib.load(model_path)
            feature_info = joblib.load(feature_path)
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise

def is_model_loaded():
    """Check if model is loaded"""
    return model is not None

class LoanApplication(BaseModel):
    annual_inc: float
    loan_amnt: float  
    fico_score: int
    dti: float
    experience: int

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    recommendation: str

@app.get("/")
async def root():
    return {"message": "Loan Default Prediction API", "status": "active"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": is_model_loaded()}

@app.post("/predict", response_model=PredictionResponse)
async def predict(application: LoanApplication):
    load_model()  # Lazy load model on first request
    if model is None:
        raise HTTPException(status_code=500, detail="Model failed to load")
    
    try:
        # Create features in correct order
        features = np.array([[
            application.annual_inc,    # revenue
            application.dti,           # dti_n
            application.loan_amnt,     # loan_amnt  
            application.fico_score,    # fico_n
            application.experience     # experience_c
        ]])
        
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        # Determine risk level and recommendation
        if probability < 0.3:
            risk_level = "low"
            recommendation = "Approve"
        elif probability < 0.6:
            risk_level = "medium" 
            recommendation = "Review further"
        else:
            risk_level = "high"
            recommendation = "Reject"
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            recommendation=recommendation
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)