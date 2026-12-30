"""Central configuration for CreditGuard – Credit Risk and Loan Default Prediction.

Risk thresholds are configurable decision-support cutoffs (not universal
financial or regulatory lending standards).
"""
from __future__ import annotations

from pathlib import Path

# Base paths (Windows- and POSIX-safe)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = PROJECT_ROOT / "static"
IMAGES_DIR = STATIC_DIR / "images"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

# Primary dataset file paths
DEFAULT_RAW_DATA_PATH = RAW_DATA_DIR / "credit_risk_dataset.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "credit_risk_processed.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_split.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_split.csv"

# Public dataset mirror metadata (for reproducible download & documentation)
DATASET_SOURCE_URL = (
    "https://raw.githubusercontent.com/PhilChodrow/ml-notes/main/data/"
    "credit-risk/credit_risk_dataset.csv"
)
DATASET_KAGGLE_URL = "https://www.kaggle.com/datasets/laotse/credit-risk-dataset"

# Saved model & pipeline artifacts
LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression.pkl"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Target column
TARGET_COLUMN = "loan_status"

# Canonical schema for the Credit Risk Dataset
NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

# Human-readable labels for UI and explainability
FEATURE_LABELS = {
    "person_age": "Age (Years)",
    "person_income": "Annual Income ($)",
    "person_emp_length": "Employment Length (Years)",
    "loan_amnt": "Loan Amount ($)",
    "loan_int_rate": "Interest Rate (%)",
    "loan_percent_income": "Loan-to-Income Ratio",
    "cb_person_cred_hist_length": "Credit History Length (Years)",
    "person_home_ownership": "Home Ownership",
    "loan_intent": "Loan Intent",
    "loan_grade": "Loan Grade",
    "cb_person_default_on_file": "Previous Default History",
}

# Allowed categorical options and sensible validation bounds for the web form
CATEGORICAL_OPTIONS = {
    "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "loan_intent": [
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "DEBTCONSOLIDATION",
        "HOMEIMPROVEMENT",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}

NUMERIC_BOUNDS = {
    "person_age": (18, 100),
    "person_income": (1000, 10_000_000),
    "person_emp_length": (0, 60),
    "loan_amnt": (500, 500_000),
    "loan_int_rate": (1.0, 40.0),
    "cb_person_cred_hist_length": (0, 60),
}

# Configurable risk classification thresholds (experimental decision-support)
RISK_THRESHOLDS = {
    "low_max": 0.30,      # probability < 0.30 -> Low Risk
    "medium_max": 0.60,   # 0.30 <= probability < 0.60 -> Medium Risk
    # probability >= 0.60 -> High Risk
}

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Synthetic fallback notice flag filename
SYNTHETIC_FLAG_PATH = RAW_DATA_DIR / "IS_SYNTHETIC.flag"
