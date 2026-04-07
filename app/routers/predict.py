from fastapi import APIRouter, Request
from pydantic import BaseModel
from scipy.sparse import hstack
from typing import List
from ml.preprocess import clean_text
from typing import Optional

router = APIRouter()

class TransactionRequest(BaseModel):
  description: str
  amount: Optional[float] = None

class PredictionResponse(TransactionRequest):
  category: str
  confidence: float

@router.post("/predict")
def predict(transaction: TransactionRequest, request: Request):
  # retrieve the models
  model = request.app.state._model
  vectorizer = request.app.state._vectorizer
  scaler = request.app.state._scaler
  
  # transform the description into cleaner description
  cleaned_description = clean_text(transaction.description)
  # vectorizer.transform -> takes a text string like "tim hortons" and converts it into a sparse vector of TF-IDF scores
  tfidf = vectorizer.transform([cleaned_description])
  
  # include amount as weight for prediction
  amount = [[transaction.amount or 0]]
  # scaler.transform -> takes "number" and normalizes it based on learning mean and std deviation
  amount_scaled = scaler.transform(amount)
  combined = hstack([tfidf, amount_scaled])
  
  # make prediction
  category = model.predict(combined)[0]
  confidence = round(max(model.predict_proba(combined)[0]), 4)
  return PredictionResponse(category=category, confidence=confidence, description=transaction.description, amount=(transaction.amount or 0))

@router.post("/predict/batch")
def batch_predict(transactions: List[TransactionRequest], request: Request):
  model = request.app.state._model
  vectorizer = request.app.state._vectorizer
  scaler = request.app.state._scaler

  # extract descriptions
  cleaned_descriptions = [clean_text(t.description) for t in transactions]
  tfidf = vectorizer.transform(cleaned_descriptions)

  amounts = [[t.amount or 0] for t in transactions]
  amounts_scaled = scaler.transform(amounts)
  combined = hstack([tfidf, amounts_scaled])

  predictions = model.predict(combined)
  probabilities = model.predict_proba(combined)
  confidences = [(round(max(probability),4)) for probability in probabilities]

  return [
    (PredictionResponse(category=prediction, confidence=confidence, description=transaction.description, amount=transaction.amount)) for transaction, prediction, confidence in zip(transactions, predictions, confidences)
  ]

@router.get("/health")
def health(request: Request):
  model = request.app.state._model
  return {
    "status": "ok",
    "model": "LogisticRegression",
    "vectorizer": "TfidfVectorizer",
    "categories": model.classes_.tolist(),
    "num_categories": len(model.classes_),
  }