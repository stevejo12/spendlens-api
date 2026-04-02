from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from ml.preprocess import clean_text
import pandas as pd
import joblib

def train():
  # load
  datafile = pd.read_csv('./data/sample_transactions.csv', sep=";")
  descriptions = datafile['description'].apply(clean_text)
  categories = datafile['category']
  amounts = datafile['amount']

  # test_size=0.2 => split how much % you want to be the test data
  # random_state=42 => makes the "random" split the same everytime we run the code
  # stratify=Y => Addresses Class Imbalance: In cases where some classes are rare (and dataset still small)
  descriptions_train, descriptions_test, categories_train, categories_test, amounts_train, amounts_test = train_test_split(descriptions, categories, amounts, test_size=0.2, random_state=42, stratify=categories)

  # reshape it into matrix rather than flat list
  amounts_train = amounts_train.values.reshape(-1,1)
  amounts_test = amounts_test.values.reshape(-1,1)

  # Training the model
  # implement TF-IDF
  vectorizer = TfidfVectorizer(
    stop_words='english', 
    token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    ngram_range=(1,2),
    # min_df=2, # ignore document(row) frequency of _ (to remove v.rare occurance)
    max_df=0.95 # ignore occurance which happens above _% of the time
  )
  tfidf_matrix = vectorizer.fit_transform(descriptions_train)

  scaler = StandardScaler()
  amounts_train_scaled = scaler.fit_transform(amounts_train)

  combinedTrainMatrix = hstack([tfidf_matrix, amounts_train_scaled])

  # Logistic Regression
  # Training Classifier based on "feature names"
  model = LogisticRegression()
  model.fit(combinedTrainMatrix, categories_train)

  descriptions_test_tfidf = vectorizer.transform(descriptions_test)
  amounts_test_scaled = scaler.transform(amounts_test)
  combinedTestMatrix = hstack([descriptions_test_tfidf, amounts_test_scaled])

  predictions = model.predict(combinedTestMatrix)

  # save the model into a file
  joblib.dump(model, 'models/classifier.joblib')
  joblib.dump(vectorizer, 'models/vectorizer.joblib')
  joblib.dump(scaler, "models/scaler.joblib")
  print(classification_report(categories_test, predictions,zero_division=0))
  # Precision = True Positive / (True Positive + False Positive)
  # Recall = True Positive / (True Positive + False Negative)
  # F1-Score = 2 x (Precision x Recall) / (Precision + Recall)