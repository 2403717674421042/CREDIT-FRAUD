"""Prediction, validation, risk banding, and local explanation utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_OPTIONS,
    FEATURE_LABELS,
    LOGISTIC_MODEL_PATH,
    METADATA_PATH,
    NUMERIC_BOUNDS,
    RANDOM_FOREST_MODEL_PATH,
    RISK_THRESHOLDS,
)
from src.evaluation import format_feature_label
from src.preprocessing import get_feature_names

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest Classifier",
    "logistic_regression": "Logistic Regression",
}

MODEL_PATHS = {
    "random_forest": RANDOM_FOREST_MODEL_PATH,
    "logistic_regression": LOGISTIC_MODEL_PATH,
}


class ModelNotAvailableError(RuntimeError):
    """Raised when required trained model artifacts are missing."""


class InputValidationError(ValueError):
    """Raised when user-submitted prediction inputs fail validation."""


_CACHE: Dict[str, object] = {}


def clear_cache() -> None:
    """Clear in-memory cached models/metadata (useful after retraining or in tests)."""
    _CACHE.clear()


def load_metadata(path: Path = METADATA_PATH) -> Dict:
    """Load saved training metadata JSON."""
    if not path.exists():
        raise ModelNotAvailableError(
            "Model metadata file not found. Run 'python src/train.py' first to train models."
        )
    if "metadata" not in _CACHE:
        with open(path, "r", encoding="utf-8") as f:
            _CACHE["metadata"] = json.load(f)
    return _CACHE["metadata"]  # type: ignore[return-value]


def load_model(model_key: str):
    """Load a trained imblearn Pipeline model from disk."""
    if model_key not in MODEL_PATHS:
        raise InputValidationError(
            f"Unknown model selection '{model_key}'. "
            f"Choose one of: {list(MODEL_PATHS.keys())}."
        )
    path = MODEL_PATHS[model_key]
    if not path.exists():
        raise ModelNotAvailableError(
            f"Trained model file '{path.name}' not found. "
            "Run 'python src/train.py' to generate model artifacts."
        )
    cache_key = f"model_{model_key}"
    if cache_key not in _CACHE:
        _CACHE[cache_key] = joblib.load(path)
    return _CACHE[cache_key]


def validate_and_parse_input(raw_data: Dict) -> Tuple[Dict, List[str]]:
    """Validate raw form/JSON input and compute derived loan-to-income ratio.

    Returns:
        (validated_feature_dict, warnings_list)
    Raises:
        InputValidationError with clear user-facing error message.
    """
    errors: List[str] = []
    warnings: List[str] = []
    parsed: Dict = {}

    required_numeric = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "cb_person_cred_hist_length",
    ]
    for field in required_numeric:
        raw_val = raw_data.get(field)
        label = FEATURE_LABELS.get(field, field)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{label} is required.")
            continue
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue
        if not np.isfinite(num_val):
            errors.append(f"{label} must be a finite number.")
            continue
        lo, hi = NUMERIC_BOUNDS[field]
        if num_val < lo or num_val > hi:
            errors.append(f"{label} must be between {lo:g} and {hi:g}.")
            continue
        parsed[field] = int(num_val) if field in ("person_age", "cb_person_cred_hist_length") else round(num_val, 2)

    required_cat = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]
    for field in required_cat:
        raw_val = raw_data.get(field)
        label = FEATURE_LABELS.get(field, field)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{label} is required.")
            continue
        val = str(raw_val).strip().upper()
        allowed = CATEGORICAL_OPTIONS[field]
        if val not in allowed:
            errors.append(f"{label} must be one of: {', '.join(allowed)}.")
            continue
        parsed[field] = val

    if errors:
        raise InputValidationError(" ".join(errors))

    # Cross-field domain sanity checks
    if parsed["person_emp_length"] > max(0, parsed["person_age"] - 14):
        raise InputValidationError(
            "Employment Length cannot exceed Age minus 14 years."
        )
    if parsed["cb_person_cred_hist_length"] > max(0, parsed["person_age"] - 14):
        warnings.append(
            "Credit history length is unusually long relative to applicant age."
        )

    # Compute derived ratio automatically (consistent with dataset schema)
    lti = parsed["loan_amnt"] / parsed["person_income"]
    parsed["loan_percent_income"] = round(float(lti), 4)
    if lti > 1.0:
        warnings.append(
            f"Loan-to-income ratio is {lti:.2f} (loan exceeds annual income), which is outside most training records."
        )

    return parsed, warnings


def classify_risk(probability: float, thresholds: Dict | None = None) -> Dict:
    """Map predicted default probability to a configurable risk category."""
    cfg = thresholds or RISK_THRESHOLDS
    low_max = float(cfg["low_max"])
    med_max = float(cfg["medium_max"])

    if probability < low_max:
        return {
            "category": "Low Risk",
            "badge_class": "success",
            "color": "#10B981",
            "summary": "Predicted default probability falls below the configured low-risk threshold.",
            "next_steps": [
                "Proceed with standard automated or streamlined verification checks.",
                "Confirm reported income, employment status, and loan purpose documentation.",
                "Review standard loan terms consistent with institutional policy.",
            ],
        }
    if probability < med_max:
        return {
            "category": "Medium Risk",
            "badge_class": "warning",
            "color": "#F59E0B",
            "summary": "Predicted default probability falls in the intermediate review band.",
            "next_steps": [
                "Route application for manual underwriter review and debt-to-income verification.",
                "Examine credit bureau details, repayment history, and stability of income.",
                "Evaluate risk-mitigating options such as adjusted loan amount, tenure, or collateral.",
            ],
        }
    return {
        "category": "High Risk",
        "badge_class": "danger",
        "color": "#EF4444",
        "summary": "Predicted default probability meets or exceeds the configured high-risk threshold.",
        "next_steps": [
            "Conduct enhanced due diligence and independent income/credit verification.",
            "Assess existing obligations, previous default context, and affordability stress tests.",
            "Require senior risk review before any lending decision; consider alternative structures if applicable.",
        ],
    }


def _explain_prediction(
    model_key: str,
    pipeline,
    input_df: pd.DataFrame,
    parsed_input: Dict,
    metadata: Dict,
) -> Tuple[List[Dict], str]:
    """Compute top individual features influencing this prediction (non-causal).

    - Logistic Regression: exact local log-odds contributions (coef * transformed value).
    - Random Forest: exact TreeExplainer SHAP values when available, with a graceful
      fallback to z-score × global feature importance.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_feature_names(preprocessor)
    X_trans = preprocessor.transform(input_df)
    x_row = np.asarray(X_trans[0], dtype=float)

    method_name = ""
    contributions: List[Dict] = []

    if model_key == "logistic_regression":
        method_name = "Exact Logistic Regression Log-Odds Contribution"
        raw_contribs = classifier.coef_[0] * x_row
        # Group OneHot contributions back to their parent feature
        grouped: Dict[str, float] = {}
        for fname, cval in zip(feature_names, raw_contribs):
            parent = _parent_feature(fname, input_df.columns.tolist())
            grouped[parent] = grouped.get(parent, 0.0) + float(cval)

        for feat, val in sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)[:6]:
            direction = "increases" if val >= 0 else "decreases"
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, format_feature_label(feat)),
                    "value": _display_input_value(feat, parsed_input.get(feat)),
                    "contribution": round(val, 4),
                    "abs_contribution": round(abs(val), 4),
                    "direction": direction,
                }
            )
        return contributions, method_name

    # Random Forest: try SHAP TreeExplainer for exact local attribution
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(classifier)
        shap_vals = explainer.shap_values(X_trans)
        # Handle SHAP binary output shapes cleanly across SHAP versions
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[1][0], dtype=float)
        elif np.ndim(shap_vals) == 3:
            row_shap = np.asarray(shap_vals[0, :, 1], dtype=float)
        else:
            row_shap = np.asarray(shap_vals[0], dtype=float)

        grouped_shap: Dict[str, float] = {}
        for fname, sval in zip(feature_names, row_shap):
            parent = _parent_feature(fname, input_df.columns.tolist())
            grouped_shap[parent] = grouped_shap.get(parent, 0.0) + float(sval)

        method_name = "SHAP TreeExplainer (Local Feature Attribution)"
        for feat, val in sorted(grouped_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:6]:
            direction = "increases" if val >= 0 else "decreases"
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, format_feature_label(feat)),
                    "value": _display_input_value(feat, parsed_input.get(feat)),
                    "contribution": round(val, 4),
                    "abs_contribution": round(abs(val), 4),
                    "direction": direction,
                }
            )
        return contributions, method_name
    except Exception:
        # Fallback: global RF grouped importance + comparison to training median
        method_name = "Random Forest Global Importance with Training-Median Context"
        ref_stats = metadata.get("reference_stats", {})
        for item in metadata.get("feature_importance_grouped", [])[:6]:
            feat = item["feature"]
            val = parsed_input.get(feat)
            direction = "neutral"
            if feat in ref_stats and isinstance(val, (int, float)):
                med = ref_stats[feat]["median"]
                if feat in ("person_income", "person_emp_length", "cb_person_cred_hist_length"):
                    direction = "increases" if val < med else "decreases"
                else:
                    direction = "increases" if val > med else "decreases"
            contributions.append(
                {
                    "feature": feat,
                    "label": item["label"],
                    "value": _display_input_value(feat, val),
                    "contribution": round(float(item["importance"]), 4),
                    "abs_contribution": round(float(item["importance"]), 4),
                    "direction": direction,
                }
            )
        return contributions, method_name


def _parent_feature(encoded_name: str, original_cols: List[str]) -> str:
    for col in sorted(original_cols, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(f"{col}_"):
            return col
    return encoded_name


def _display_input_value(feat: str, val) -> str:
    if val is None:
        return "N/A"
    if feat in ("person_income", "loan_amnt"):
        return f"${val:,.0f}"
    if feat == "loan_int_rate":
        return f"{val:.2f}%"
    if feat == "loan_percent_income":
        return f"{val * 100:.1f}%"
    if feat == "cb_person_default_on_file":
        return "Yes" if val == "Y" else "No"
    if feat in ("person_age", "person_emp_length", "cb_person_cred_hist_length"):
        return f"{val:g} yrs"
    return str(val).replace("DEBTCONSOLIDATION", "Debt Consolidation").replace("HOMEIMPROVEMENT", "Home Improvement").title()


def predict_loan_default(
    raw_input: Dict,
    model_choice: str = "best",
) -> Dict:
    """Validate input, run model inference, classify risk, and explain prediction."""
    metadata = load_metadata()
    parsed, warnings = validate_and_parse_input(raw_input)

    if model_choice == "best" or not model_choice:
        selected_key = metadata.get("champion_model", "random_forest")
    else:
        selected_key = str(model_choice).strip().lower()

    pipeline = load_model(selected_key)

    # Order columns identically to training schema
    expected_cols = metadata["numeric_features"] + metadata["categorical_features"]
    input_df = pd.DataFrame([{col: parsed[col] for col in expected_cols}])

    default_prob = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_class = int(pipeline.predict(input_df)[0])
    thresholds = metadata.get("risk_thresholds", RISK_THRESHOLDS)
    risk_info = classify_risk(default_prob, thresholds)

    contributions, explain_method = _explain_prediction(
        selected_key, pipeline, input_df, parsed, metadata
    )

    return {
        "model_key": selected_key,
        "model_name": MODEL_DISPLAY_NAMES.get(selected_key, selected_key),
        "predicted_class": predicted_class,
        "predicted_label": "Default" if predicted_class == 1 else "No Default",
        "default_probability": round(default_prob, 4),
        "default_probability_pct": round(default_prob * 100, 2),
        "non_default_probability_pct": round((1.0 - default_prob) * 100, 2),
        "risk": risk_info,
        "risk_thresholds": thresholds,
        "input_summary": parsed,
        "loan_to_income_pct": round(parsed["loan_percent_income"] * 100, 1),
        "top_factors": contributions,
        "explain_method": explain_method,
        "warnings": warnings,
        "disclaimer": (
            "Experimental decision-support output only. Predictions are generated "
            "by a machine learning model trained on historical data and must not be "
            "used as an automated or final lending decision."
        ),
    }
