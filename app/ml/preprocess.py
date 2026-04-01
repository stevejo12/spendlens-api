import re
from typing import List

def clean_text(text: str) -> str:
  if not isinstance(text, str):
    return ""

  # make sure all the text learned is on lower case setting
  text = text.lower()

  # remove special characters => keep only alphanumeric values
  text = re.sub(r"[^a-z0-9\s]", " ", text)

  # Remove standalone numbers
  text = re.sub(r"\b\d+\b", " ", text)

  # remove extra whitespaces
  text = re.sub(r"\s+", " ", text).strip()

  return text

# function to process List of texts
def preprocess_batch(texts: List[str]) -> List[str]:
  return [clean_text(text) for text in texts]

# function to clean up the empty string of texts
def clean_empty(texts: List[str]) -> List[str]:
  return [text for text in texts if text.strip() != ""]
