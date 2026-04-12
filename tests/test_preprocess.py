from ml.preprocess import clean_text, preprocess_batch

import pytest

@pytest.mark.parametrize("input_text, expected_output", [
  # 1. Test special character removal
  ("PAYROLL DEPOSIT - ACME CORP", "payroll deposit acme corp"),
  ("AMAZON.CA", "amazon ca"),

  # 2. Test standalone number removal
  ("TIM HORTONS #1234", "tim hortons"),
  ("WALMART SUPERCNTR #4521", "walmart supercntr"),
  
  # 3. Test that numbers inside words are KEPT
  ("7eleven Victoria", "7eleven victoria"),
  
  # 4. Test whitespace normalization
  ("  too    many   spaces  ", "too many spaces"),
  ("line\nbreak\ttab", "line break tab"),
  
  # 5. Edge cases
  ("", ""), # Empty string
  ("!!!", ""), # Only symbols
  ("123 456", ""), # Only standalone numbers
])

def test_clean_text(input_text, expected_output):
  assert clean_text(input_text) == expected_output


@pytest.mark.parametrize("batch_input, expected_output", [
  (
    ["TIM HORTONS #1234", "PAYROLL DEPOSIT - ACME CORP", "7eleven Victoria"], 
    ["tim hortons", "payroll deposit acme corp", "7eleven victoria"]
  ),
  (
    ["mixed123", "standalone 123"], 
    ["mixed123", "standalone"]
  ),
])
def test_preprocess_batch_variations(batch_input, expected_output):
  assert preprocess_batch(batch_input) == expected_output