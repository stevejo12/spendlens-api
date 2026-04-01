import os
from fastapi import FastAPI
from app.ml.train import train

MODEL_PATH = "app/ml/load.py";

if not os.path.exists(MODEL_PATH):
  print("Training now...")
  train()

app = FastAPI()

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