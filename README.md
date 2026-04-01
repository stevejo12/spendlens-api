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
