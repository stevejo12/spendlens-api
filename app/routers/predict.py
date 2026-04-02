from fastapi import APIRouter
from pydantic import BaseModel
from scipy.sparse import hstack
from typing import Optional
import joblib

router = APIRouter()

# Load model and vectorizer
def get_model():
  return joblib.load("models/classifier.joblib")

def get_vectorizer():
  return joblib.load("models/vectorizer.joblib")

def get_scaler():
  return joblib.load("models/scaler.joblib")

class TransactionRequest(BaseModel):
  description: str
  amount: Optional[float] = None

class PredictionResponse(BaseModel):
  category: str
  confidence: float

@router.post("/predict")
def predict(transaction: TransactionRequest):
  from ml.preprocess import clean_text
  # retrieve the models
  model = get_model()
  vectorizer = get_vectorizer()
  scaler = get_scaler()
  
  # transform the description into cleaner description
  cleaned = clean_text(transaction.description)
  # vectorizer.transform -> takes a text string like "tim hortons" and converts it into a sparse vector of TF-IDF scores
  tfidf = vectorizer.transform([cleaned])
  
  # include amount as weight for prediction
  amount = [[transaction.amount or 0]]
  # scaler.transform -> takes "number" and normalizes it based on learning mean and std deviation
  amount_scaled = scaler.transform(amount)
  combined = hstack([tfidf, amount_scaled])
  
  # make prediction
  category = model.predict(combined)[0]
  confidence = round(max(model.predict_proba(combined)[0]), 4)
  return PredictionResponse(category=category, confidence=confidence)

@router.get("/health")
def health():
  model = get_model()
  return {
    "status": "ok",
    "model": "LogisticRegression",
    "vectorizer": "TfidfVectorizer",
    "categories": model.classes_.tolist(),
    "num_categories": len(model.classes_),
  }