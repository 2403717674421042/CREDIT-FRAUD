"""Automated test suite for CreditGuard ML pipeline and Flask web application."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from src.config import (
    DEFAULT_RAW_DATA_PATH,
    IMAGES_DIR,
    LOGISTIC_MODEL_PATH,
    METADATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_MODEL_PATH,
    SCALER_PATH,
)
from src.prediction import (
    InputValidationError,
    classify_risk,
    predict_loan_default,
    validate_and_parse_input,
)
from src.preprocessing import clean_dataset, load_dataset


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _sample_low_risk():
    return {
        "person_age": 38,
        "person_income": 98000,
        "person_emp_length": 10,
        "loan_amnt": 7000,
        "loan_int_rate": 7.49,
        "cb_person_cred_hist_length": 12,
        "person_home_ownership": "MORTGAGE",
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "cb_person_default_on_file": "N",
    }


def _sample_high_risk():
    return {
        "person_age": 24,
        "person_income": 25000,
        "person_emp_length": 0.5,
        "loan_amnt": 15000,
        "loan_int_rate": 17.9,
        "cb_person_cred_hist_length": 2,
        "person_home_ownership": "RENT",
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "E",
        "cb_person_default_on_file": "Y",
    }


def test_dataset_and_artifacts_exist():
    assert DEFAULT_RAW_DATA_PATH.exists()
    assert LOGISTIC_MODEL_PATH.exists()
    assert RANDOM_FOREST_MODEL_PATH.exists()
    assert PREPROCESSOR_PATH.exists()
    assert SCALER_PATH.exists()
    assert METADATA_PATH.exists()
    for name in [
        "confusion_matrices.png",
        "roc_curve.png",
        "precision_recall_curve.png",
        "model_comparison.png",
        "feature_importance.png",
    ]:
        assert (IMAGES_DIR / name).exists(), f"Missing evaluation plot: {name}"


def test_preprocessing_cleaning():
    raw_df = load_dataset()
    cleaned_df, report = clean_dataset(raw_df)
    assert len(cleaned_df) == report["final_rows"]
    assert cleaned_df.duplicated().sum() == 0
    assert cleaned_df["person_age"].between(18, 100).all()
    assert cleaned_df["loan_status"].isin([0, 1]).all()


def test_validation_rejects_bad_inputs():
    bad = _sample_low_risk()
    bad["person_age"] = "not_a_number"
    with pytest.raises(InputValidationError):
        validate_and_parse_input(bad)

    missing = _sample_low_risk()
    del missing["person_income"]
    with pytest.raises(InputValidationError):
        validate_and_parse_input(missing)

    impossible_emp = _sample_low_risk()
    impossible_emp["person_age"] = 22
    impossible_emp["person_emp_length"] = 20
    with pytest.raises(InputValidationError):
        validate_and_parse_input(impossible_emp)

    bad_cat = _sample_low_risk()
    bad_cat["loan_grade"] = "Z"
    with pytest.raises(InputValidationError):
        validate_and_parse_input(bad_cat)


def test_risk_thresholds():
    assert classify_risk(0.15)["category"] == "Low Risk"
    assert classify_risk(0.45)["category"] == "Medium Risk"
    assert classify_risk(0.75)["category"] == "High Risk"


def test_predictions_both_models():
    for model_key in ("random_forest", "logistic_regression", "best"):
        low_res = predict_loan_default(_sample_low_risk(), model_choice=model_key)
        high_res = predict_loan_default(_sample_high_risk(), model_choice=model_key)
        assert 0.0 <= low_res["default_probability"] <= 1.0
        assert 0.0 <= high_res["default_probability"] <= 1.0
        assert high_res["default_probability"] > low_res["default_probability"]
        assert len(low_res["top_factors"]) > 0
        assert len(high_res["risk"]["next_steps"]) > 0


def test_flask_pages_and_api(client):
    for route in ("/", "/dashboard", "/predict", "/about", "/api/health", "/api/dashboard"):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"

    # Verify /api/dashboard returns real metrics
    dash_data = client.get("/api/dashboard").get_json()
    assert dash_data["dataset_analytics"]["total_customers"] > 30000
    assert "random_forest" in dash_data["models"]
    assert "logistic_regression" in dash_data["models"]

    # Valid POST form prediction
    form_resp = client.post("/predict", data={**_sample_high_risk(), "model_choice": "random_forest"})
    assert form_resp.status_code == 200
    assert b"Risk Assessment Result" in form_resp.data

    # Invalid POST form prediction must NOT crash (returns 200 with error message)
    bad_form = client.post("/predict", data={"person_age": "abc", "person_income": "-50"})
    assert bad_form.status_code == 200
    assert b"Validation / System Error" in bad_form.data

    # Valid JSON API prediction
    api_resp = client.post("/api/predict", json={**_sample_low_risk(), "model_choice": "logistic_regression"})
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert "default_probability_pct" in payload
    assert payload["model_key"] == "logistic_regression"

    # Invalid JSON API prediction returns 400 cleanly
    bad_api = client.post("/api/predict", json={"person_age": 12})
    assert bad_api.status_code == 400
    assert "error" in bad_api.get_json()

    # Unknown route returns styled 404
    not_found = client.get("/does-not-exist")
    assert not_found.status_code == 404
