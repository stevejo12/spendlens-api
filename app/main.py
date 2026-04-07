import os
import joblib
import uvicorn
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.routers.predict import router

@asynccontextmanager
async def lifespan(app: FastAPI):
  if not os.path.exists("models/classifier.joblib"):
    from ml.train import train
    train()

  app.state._model = joblib.load("models/classifier.joblib")
  app.state._vectorizer = joblib.load("models/vectorizer.joblib")
  app.state._scaler = joblib.load("models/scaler.joblib")
  yield

app = FastAPI(lifespan=lifespan)
app.include_router(router)

"""
TO DO
A) Improve dataset size
B) Improve preprocessing
C) Try Naive Bayes
D) Add amount as feature
E) Move to backend API integration
"""

@app.get("/")
def read_root():
  return {"Welcome to SpendLens Backend Application"}

if __name__ == "__main__":
  uvicorn.run("app.main:app", reload=True)