import torch
import torch.nn as nn
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()

data = [
  ("Starbucks coffee downtown", "Coffee"),
  ("Uber ride to airport", "Transport"),
  ("Amazon electronics order", "Shopping"),
  ("Walmart groceries", "Groceries"),
  ("McDonald's lunch meal", "Food"),
]

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [x[0] for x in data]
labels = [x[1] for x in data]

embeddings = model.encode(texts)

@app.get("/")
def root():
  return {"message": "SpendLens embedding API running 🚀"}

@app.get("/embeddings")
def get_embeddings():
  return {"shape": np.array(embeddings).shape}
