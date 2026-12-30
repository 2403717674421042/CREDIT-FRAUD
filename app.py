"""CREDITGUARD – AI Powered Credit Risk Analytics (Flask Web Application)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict

from flask import Flask, jsonify, render_template, request

# Ensure src package imports cleanly on Windows & POSIX
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATEGORICAL_OPTIONS,
    FEATURE_LABELS,
    NUMERIC_BOUNDS,
    RISK_THRESHOLDS,
)
from src.prediction import (
    MODEL_DISPLAY_NAMES,
    InputValidationError,
    ModelNotAvailableError,
    load_metadata,
    predict_loan_default,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_app() -> Flask:
    """Application factory for CreditGuard Flask app."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False

    def _safe_metadata() -> Dict | None:
        try:
            return load_metadata()
        except ModelNotAvailableError:
            return None

    @app.context_processor
    def inject_globals():
        meta = _safe_metadata()
        return {
            "app_name": "CreditGuard",
            "app_tagline": "AI Powered Credit Risk Analytics",
            "models_ready": meta is not None,
            "champion_model": (
                MODEL_DISPLAY_NAMES.get(meta["champion_model"], meta["champion_model"])
                if meta
                else None
            ),
            "risk_thresholds": meta.get("risk_thresholds", RISK_THRESHOLDS) if meta else RISK_THRESHOLDS,
            "is_synthetic": meta.get("is_synthetic", False) if meta else False,
        }

    # ------------------------------------------------------------------
    # Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        meta = _safe_metadata()
        highlights = None
        if meta:
            champ_key = meta["champion_model"]
            champ_metrics = meta["models"][champ_key]
            highlights = {
                "total_records": meta["cleaning_report"]["final_rows"],
                "default_rate": meta["dataset_analytics"]["default_rate"],
                "roc_auc": champ_metrics["roc_auc"],
                "recall": champ_metrics["recall"],
                "champion_name": MODEL_DISPLAY_NAMES.get(champ_key, champ_key),
            }
        return render_template("index.html", active_page="home", highlights=highlights)

    @app.route("/dashboard")
    def dashboard():
        meta = _safe_metadata()
        if not meta:
            return (
                render_template(
                    "dashboard.html",
                    active_page="dashboard",
                    metadata=None,
                    error_message=(
                        "Trained model artifacts were not found. "
                        "Please run 'python src/train.py' to train models and generate analytics."
                    ),
                ),
                503,
            )
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            metadata=meta,
            error_message=None,
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        meta = _safe_metadata()
        result = None
        error_message = None
        form_values = {}
        selected_model = "best"

        if request.method == "POST":
            form_values = request.form.to_dict()
            selected_model = form_values.get("model_choice", "best")
            try:
                result = predict_loan_default(form_values, model_choice=selected_model)
            except InputValidationError as exc:
                error_message = str(exc)
            except ModelNotAvailableError as exc:
                error_message = str(exc)
            except Exception as exc:
                logger.exception("Unexpected error during prediction: %s", exc)
                error_message = (
                    "An unexpected error occurred while running the prediction. "
                    "Please verify your input values and try again."
                )

        return render_template(
            "prediction.html",
            active_page="predict",
            metadata=meta,
            result=result,
            error_message=error_message,
            form_values=form_values,
            selected_model=selected_model,
            categorical_options=CATEGORICAL_OPTIONS,
            numeric_bounds=NUMERIC_BOUNDS,
            feature_labels=FEATURE_LABELS,
            model_names=MODEL_DISPLAY_NAMES,
        )

    @app.route("/about")
    def about():
        meta = _safe_metadata()
        return render_template("about.html", active_page="about", metadata=meta)

    # ------------------------------------------------------------------
    # JSON API Endpoints
    # ------------------------------------------------------------------
    @app.route("/api/health")
    def api_health():
        meta = _safe_metadata()
        return jsonify(
            {
                "status": "ok" if meta else "models_missing",
                "models_ready": meta is not None,
                "champion_model": meta["champion_model"] if meta else None,
            }
        )

    @app.route("/api/dashboard")
    def api_dashboard():
        meta = _safe_metadata()
        if not meta:
            return (
                jsonify(
                    {
                        "error": "Model artifacts not found. Run 'python src/train.py' first."
                    }
                ),
                503,
            )
        return jsonify(
            {
                "dataset_name": meta["dataset_name"],
                "is_synthetic": meta["is_synthetic"],
                "trained_at": meta["trained_at"],
                "champion_model": meta["champion_model"],
                "champion_model_name": MODEL_DISPLAY_NAMES.get(
                    meta["champion_model"], meta["champion_model"]
                ),
                "smote_applied": meta["smote_applied"],
                "risk_thresholds": meta["risk_thresholds"],
                "cleaning_report": meta["cleaning_report"],
                "train_rows": meta["train_rows"],
                "test_rows": meta["test_rows"],
                "dataset_analytics": meta["dataset_analytics"],
                "models": {
                    k: {
                        "name": MODEL_DISPLAY_NAMES.get(k, k),
                        "accuracy": v["accuracy"],
                        "precision": v["precision"],
                        "recall": v["recall"],
                        "f1_score": v["f1_score"],
                        "roc_auc": v["roc_auc"],
                        "pr_auc": v["pr_auc"],
                        "cv_roc_auc": v["cv_roc_auc"],
                        "confusion_matrix": v["confusion_matrix"],
                        "best_params": v["best_params"],
                        "curves": v["curves"],
                    }
                    for k, v in meta["models"].items()
                },
                "feature_importance_grouped": meta["feature_importance_grouped"],
                "feature_importance_encoded": meta["feature_importance_encoded"][:12],
            }
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify({"error": "Invalid JSON payload. Expected a JSON object."}),
                400,
            )
        model_choice = str(payload.get("model_choice", "best"))
        try:
            result = predict_loan_default(payload, model_choice=model_choice)
            return jsonify(result), 200
        except InputValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except ModelNotAvailableError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            logger.exception("API prediction error: %s", exc)
            return jsonify({"error": "Internal prediction error occurred."}), 500

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return (
            render_template(
                "error.html",
                code=404,
                title="Page Not Found",
                message="The page you requested does not exist on CreditGuard.",
                active_page="",
            ),
            404,
        )

    @app.errorhandler(500)
    def server_error(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return (
            render_template(
                "error.html",
                code=500,
                title="Unexpected Server Error",
                message="Something went wrong while processing your request.",
                active_page="",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
