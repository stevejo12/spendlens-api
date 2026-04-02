from fastapi import APIRouter
from pydantic import BaseModel
import joblib

router = APIRouter()

# Load model and vectorizer
def get_model():
  return joblib.load("models/classifier.joblib")

def get_vectorizer():
  return joblib.load("models/vectorizer.joblib")

class TransactionRequest(BaseModel):
  description: str

class PredictionResponse(BaseModel):
  category: str
  confidence: float

@router.post("/predict")
def predict(transaction: TransactionRequest):
  from ml.preprocess import clean_text
  model = get_model()
  vectorizer = get_vectorizer()
  cleaned = clean_text(transaction.description)
  tfidf = vectorizer.transform([cleaned])
  category = model.predict(tfidf)[0]
  confidence = round(max(model.predict_proba(tfidf)[0]), 4)
  return PredictionResponse(category=category, confidence=confidence)

@router.get("/health")
def health():
  return {
    "status": "ok",
    "model": "LogisticRegression",
    "vectorizer": "TfidfVectorizer",
    "categories": model.classes_.tolist(),
    "num_categories": len(model.classes_),
  }