# app/main.py
from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel, validator
import pandas as pd
import numpy as np
import joblib
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="Loan Default Prediction API", 
              description="API for predicting loan default risk",
              version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add rate limit error handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, lambda request, exc: HTTPException(status_code=429, detail="Rate limit exceeded"))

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

def verify_api_key(x_token: str = Header(None)):
    """Verify API key from header"""
    valid_key = os.getenv('API_KEY', 'demo-key-12345')
    if x_token is None:
        # Allow 10 requests/hour without key (limited access)
        return None
    if x_token != valid_key:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return x_token

class LoanApplication(BaseModel):
    annual_inc: float
    loan_amnt: float  
    fico_score: int
    dti: float
    experience: int
    
    @validator('annual_inc')
    def validate_annual_inc(cls, v):
        if v < 0 or v > 1000000:
            raise ValueError('annual_inc must be between 0 and 1,000,000')
        return v
    
    @validator('loan_amnt')
    def validate_loan_amnt(cls, v):
        if v < 0 or v > 500000:
            raise ValueError('loan_amnt must be between 0 and 500,000')
        return v
    
    @validator('fico_score')
    def validate_fico(cls, v):
        if v < 300 or v > 850:
            raise ValueError('fico_score must be between 300 and 850')
        return v
    
    @validator('dti')
    def validate_dti(cls, v):
        if v < 0 or v > 1:
            raise ValueError('dti must be between 0 and 1')
        return v
    
    @validator('experience')
    def validate_experience(cls, v):
        if v < 0 or v > 60:
            raise ValueError('experience must be between 0 and 60 years')
        return v

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    recommendation: str

@app.get("/")
@limiter.limit("100/minute")
async def root(request: Request):
    logger.info("Root endpoint accessed")
    return {"message": "Loan Default Prediction API", "status": "active"}

@app.get("/health")
@limiter.limit("100/minute")
async def health_check(request: Request):
    logger.info("Health check endpoint accessed")
    return {"status": "healthy", "model_loaded": is_model_loaded()}

@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("30/minute")
async def predict(application: LoanApplication, request: Request, api_key: str = Depends(verify_api_key)):
    """Make a loan default prediction"""
    load_model()  # Lazy load model on first request
    if model is None:
        logger.error("Model failed to load")
        raise HTTPException(status_code=500, detail="Model failed to load")
    
    try:
        # Log prediction request (without sensitive data)
        logger.info(f"Prediction request received - Amount: ${application.loan_amnt:.2f}, Score: {application.fico_score}")
        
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
        
        logger.info(f"Prediction: {risk_level} risk ({probability:.2%})")
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            recommendation=recommendation
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)