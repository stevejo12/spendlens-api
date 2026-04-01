from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from ml.preprocess import preprocess_batch, clean_text
import pandas as pd
import joblib

def train():
  # load
  datafile = pd.read_csv('./data/sample_transactions.csv', sep=";")
  X = datafile['description'].apply(clean_text)
  Y = datafile['category']
  # test_size=0.2 => split how much % you want to be the test data
  # random_state=42 => makes the "random" split the same everytime we run the code
  # stratify=Y => Addresses Class Imbalance: In cases where some classes are rare (and dataset still small)
  X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

  # implement TF-IDF
  vectorizer = TfidfVectorizer(
    stop_words='english', 
    token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    ngram_range=(1,2),
    # min_df=2, # ignore document(row) frequency of _ (to remove v.rare occurance)
    max_df=0.95 # ignore occurance which happens above _% of the time
  )
  tfidf_matrix = vectorizer.fit_transform(X_train)

  # retrieve key words, and remove any insignificant word
  # ex: numbers, and one-alphabet
  feature_names = preprocess_batch(vectorizer.get_feature_names_out())
  dataframe_tfidf = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)
  # "walmart", "store" and "walmart store" do not need to be combined since it might confuse the classification later on 

  # Logistic Regression
  # Training Classifier based on "feature names"
  model = LogisticRegression()
  model.fit(tfidf_matrix, Y_train)

  X_test_tfidf = vectorizer.transform(X_test)
  predictions = model.predict(X_test_tfidf)

  # save the model into a file
  joblib.dump(model, 'models/classifier.joblib')
  joblib.dump(vectorizer, 'models/vectorizer.joblib')
  print(classification_report(Y_test, predictions,zero_division=0))
  # Precision = True Positive / (True Positive + False Positive)
  # Recall = True Positive / (True Positive + False Negative)
  # F1-Score = 2 x (Precision x Recall) / (Precision + Recall)