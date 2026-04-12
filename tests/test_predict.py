from fastapi.testclient import TestClient
from app.main import app

# client = TestClient(app)

def test_predict():
  with TestClient(app) as client:
    response = client.post("/predict", json={
      "description": "TIM HORTONS #1234",
      "amount": 7.50
    })
  assert response.status_code == 200
  assert response.json()["category"] == "food"

def test_batch_predict():
  with TestClient(app) as client:
    response = client.post("/predict/batch", json=[
      {"description": "TIM HORTONS #1234", "amount": 7.50},
      {"description": "BC HYDRO PAYMENT", "amount": 85.00}
    ])
  assert response.status_code == 200
  assert len(response.json()) == 2