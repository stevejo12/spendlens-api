# SpendLens

A transaction classification API that categorizes bank transaction descriptions using TF-IDF and Logistic Regression. Built with FastAPI.

## Categories

Entertainment, Food, Groceries, Housing, Income, Insurance, Shopping, Transfer, Utilities

## Setup

```bash
# Clone the repo
git clone https://github.com/stevejo12/spendlens.git
cd spendlens/backend

# Create virtual environment
conda create -n spendlens python=3.10
conda activate spendlens

# Install dependencies
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```

### Predict Category

```bash
POST http://localhost:8000/predict \
header "Content-Type: application/json" \
content '{"description": "TIM HORTONS #1234", amount: 7.50}'
```

Response
```json
{
  "category": "food",
  "confidence": 0.4362
}
```
(Slightly improving when amount is excluded -> 0.4371)
(Previous model without amount, it was 0.3747)

## Known Limitations

- Predictions confidence are still low to moderate (0.3 to 0.6). This is because of the parameter is only description at the moment. But the model performance is still accurate when using during training and testing data (90% accuracy)
- Shopping and groceries categories have some overlap (e.g., "WALMART") which lowers precision for shopping.
- There are still misclassifying problem (NETFLIX.COM -> should be entertainment, but classified as shopping)
- Transaction amount is not yet used as a feature, which would help disambiguate similar merchants.

## Model Performance

| Category      | Precision | Recall | F1-Score |
|---------------|-----------|--------|----------|
| Entertainment | 0.91      | 0.83   | 0.87     |
| Food          | 1.00      | 0.75   | 0.86     |
| Groceries     | 0.92      | 1.00   | 0.96     |
| Housing       | 0.92      | 1.00   | 0.96     |
| Income        | 0.90      | 0.75   | 0.82     |
| Insurance     | 1.00      | 0.83   | 0.91     |
| Shopping      | 0.61      | 0.92   | 0.73     |
| Transfer      | 1.00      | 1.00   | 1.00     |
| Utilities     | 1.00      | 1.00   | 1.00     |
| **Overall**   | **0.92**  | **0.90** | **0.90** |

## Tech Stack

- **API**: FastAPI + Uvicorn
- **ML**: scikit-learn (TF-IDF + Logistic Regression)
- **Data**: Pandas
- **Model Persistence**: Joblib