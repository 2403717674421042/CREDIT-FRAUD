"""Training pipeline for CreditGuard – Credit Risk and Loan Default Prediction.

Trains and compares Logistic Regression and Random Forest Classifier using:
- Leakage-free imblearn Pipelines (median/mode imputation, StandardScaler, OneHotEncoder)
- SMOTE resampling applied strictly to training folds only
- StratifiedKFold cross-validation hyperparameter tuning
- Held-out test set evaluation with ROC-AUC, Recall, Precision, F1, PR-AUC
- Joblib artifact persistence and evaluation chart generation
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

# Allow running directly as `python src/train.py` on Windows/POSIX
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_KAGGLE_URL,
    DATASET_SOURCE_URL,
    DEFAULT_RAW_DATA_PATH,
    IMAGES_DIR,
    LOGISTIC_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_MODEL_PATH,
    RANDOM_STATE,
    RISK_THRESHOLDS,
    SCALER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.evaluation import (
    compute_metrics,
    format_feature_label,
    generate_evaluation_plots,
)
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    detect_feature_schema,
    get_feature_names,
    inspect_dataset,
    load_dataset,
    split_and_save_dataset,
)


def _classify_risk(prob: float) -> str:
    if prob < RISK_THRESHOLDS["low_max"]:
        return "Low Risk"
    if prob < RISK_THRESHOLDS["medium_max"]:
        return "Medium Risk"
    return "High Risk"


def _compute_dataset_analytics(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> Dict:
    """Compute real summary statistics & chart distributions from the cleaned dataset."""
    total = int(len(df))
    defaults = int((df[target_col] == 1).sum())
    non_defaults = int((df[target_col] == 0).sum())
    default_rate = round(float(defaults / total * 100), 2) if total else 0.0

    # Loan amount histogram bins
    loan_counts, loan_edges = np.histogram(df["loan_amnt"].dropna(), bins=10)
    loan_labels = [
        f"${int(loan_edges[i]/1000)}k–${int(loan_edges[i+1]/1000)}k"
        for i in range(len(loan_counts))
    ]

    # Income distribution (capped at 99th percentile for readable chart display)
    income_cap = float(df["person_income"].quantile(0.98))
    income_series = df.loc[df["person_income"] <= income_cap, "person_income"]
    inc_counts, inc_edges = np.histogram(income_series.dropna(), bins=10)
    inc_labels = [
        f"${int(inc_edges[i]/1000)}k–${int(inc_edges[i+1]/1000)}k"
        for i in range(len(inc_counts))
    ]

    # Loan intent counts and default rate by intent
    intent_stats = (
        df.groupby("loan_intent")[target_col]
        .agg(["count", "mean"])
        .sort_values("count", ascending=False)
    )
    intent_labels = [str(x).replace("DEBTCONSOLIDATION", "DEBT CONSOL.").replace("HOMEIMPROVEMENT", "HOME IMPROV.").title() for x in intent_stats.index]

    # Loan grade default rate
    grade_stats = (
        df.groupby("loan_grade")[target_col]
        .agg(["count", "mean"])
        .sort_index()
    )

    return {
        "total_customers": total,
        "default_customers": defaults,
        "non_default_customers": non_defaults,
        "default_rate": default_rate,
        "avg_loan_amount": round(float(df["loan_amnt"].mean()), 2),
        "median_income": round(float(df["person_income"].median()), 2),
        "avg_interest_rate": round(float(df["loan_int_rate"].dropna().mean()), 2),
        "avg_age": round(float(df["person_age"].mean()), 1),
        "loan_amount_dist": {
            "labels": loan_labels,
            "counts": [int(c) for c in loan_counts],
        },
        "income_dist": {
            "labels": inc_labels,
            "counts": [int(c) for c in inc_counts],
            "note": f"Displays borrowers up to the 98th percentile (${income_cap:,.0f}) for clarity.",
        },
        "loan_intent_dist": {
            "labels": intent_labels,
            "counts": [int(c) for c in intent_stats["count"].tolist()],
            "default_rates": [round(float(r * 100), 2) for r in intent_stats["mean"].tolist()],
        },
        "loan_grade_dist": {
            "labels": [str(g) for g in grade_stats.index.tolist()],
            "counts": [int(c) for c in grade_stats["count"].tolist()],
            "default_rates": [round(float(r * 100), 2) for r in grade_stats["mean"].tolist()],
        },
    }


def train_and_evaluate(raw_data_path: Path | str = DEFAULT_RAW_DATA_PATH) -> Dict:
    """Execute end-to-end preprocessing, SMOTE CV tuning, evaluation, and saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("CREDITGUARD – TRAINING PIPELINE")
    print("=" * 68)

    # 1. Load & inspect raw dataset
    raw_df = load_dataset(raw_data_path)
    raw_summary = inspect_dataset(raw_df, TARGET_COLUMN)
    print(f"[1/6] Loaded dataset: {raw_summary['rows']:,} rows x {raw_summary['columns']} cols")
    print(f"      Missing values: {raw_summary['total_missing']:,} | Duplicates: {raw_summary['duplicate_rows']:,}")
    print(f"      Target counts:  {raw_summary['target_distribution']}")

    # 2. Clean dataset & stratified split
    cleaned_df, cleaning_report = clean_dataset(raw_df, TARGET_COLUMN)
    numeric_cols, categorical_cols = detect_feature_schema(cleaned_df, TARGET_COLUMN)
    X_train, X_test, y_train, y_test = split_and_save_dataset(
        cleaned_df, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE, save_splits=True
    )
    print(
        f"[2/6] Cleaned dataset: {len(cleaned_df):,} rows "
        f"(removed {cleaning_report['duplicates_removed']} dupes, "
        f"{cleaning_report['impossible_outliers_removed']} impossible outliers)"
    )
    print(f"      Split: train={len(X_train):,} | test={len(X_test):,} (stratified {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)})")
    print(f"      Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"      Categorical features ({len(categorical_cols)}): {categorical_cols}")

    # 3. Check imbalance ratio to decide whether SMOTE is appropriate
    class_counts = y_train.value_counts().sort_index()
    minority_ratio = float(class_counts.min() / len(y_train))
    use_smote = minority_ratio < 0.40
    print(
        f"[3/6] Minority class ratio on train split: {minority_ratio:.4f} -> "
        f"SMOTE enabled inside CV pipeline: {use_smote}"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # MODEL 1: Logistic Regression
    # ------------------------------------------------------------------
    print("\n[4/6] Training Model 1: Logistic Regression (5-fold Stratified CV)...")
    lr_steps = [("preprocessor", build_preprocessor(numeric_cols, categorical_cols))]
    if use_smote:
        lr_steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    lr_steps.append(
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    )
    lr_pipeline = ImbPipeline(steps=lr_steps)

    lr_param_grid = {
        "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
        "classifier__solver": ["lbfgs", "liblinear"],
    }
    lr_search = GridSearchCV(
        estimator=lr_pipeline,
        param_grid=lr_param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)
    best_lr = lr_search.best_estimator_
    print(
        f"      Best LR params: {lr_search.best_params_} | "
        f"CV ROC-AUC: {lr_search.best_score_:.4f}"
    )

    # ------------------------------------------------------------------
    # MODEL 2: Random Forest Classifier
    # ------------------------------------------------------------------
    print("\n[5/6] Training Model 2: Random Forest Classifier (5-fold Stratified CV)...")
    rf_steps = [("preprocessor", build_preprocessor(numeric_cols, categorical_cols))]
    if use_smote:
        rf_steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    rf_steps.append(
        (
            "classifier",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        )
    )
    rf_pipeline = ImbPipeline(steps=rf_steps)

    rf_param_dist = {
        "classifier__n_estimators": [150, 250, 350],
        "classifier__max_depth": [12, 18, 24, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=rf_param_dist,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    print(
        f"      Best RF params: {rf_search.best_params_} | "
        f"CV ROC-AUC: {rf_search.best_score_:.4f}"
    )

    # ------------------------------------------------------------------
    # Evaluate both models on held-out test set
    # ------------------------------------------------------------------
    print("\n[6/6] Evaluating models on held-out test set...")
    models_map = {
        "logistic_regression": best_lr,
        "random_forest": best_rf,
    }
    cv_scores = {
        "logistic_regression": round(float(lr_search.best_score_), 4),
        "random_forest": round(float(rf_search.best_score_), 4),
    }
    best_params = {
        "logistic_regression": lr_search.best_params_,
        "random_forest": rf_search.best_params_,
    }

    eval_results: Dict[str, Dict] = {}
    probas_map: Dict[str, np.ndarray] = {}

    for key, pipe in models_map.items():
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        probas_map[key] = y_proba
        metrics = compute_metrics(y_test.values, y_pred, y_proba)
        metrics["cv_roc_auc"] = cv_scores[key]
        metrics["best_params"] = best_params[key]
        eval_results[key] = metrics

        print(
            f"  -> {key:<22} | Acc={metrics['accuracy']:.4f} | "
            f"Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f}"
        )

    # Select champion model balancing ROC-AUC (primary) and minority-class Recall (tie-breaker)
    champion_key = max(
        eval_results.keys(),
        key=lambda k: (eval_results[k]["roc_auc"], eval_results[k]["recall"]),
    )
    champion_pipe = models_map[champion_key]
    print(f"\n  *** Selected Final Model: {champion_key} (ROC-AUC={eval_results[champion_key]['roc_auc']:.4f}) ***")

    # Feature importances from Random Forest
    rf_preprocessor = best_rf.named_steps["preprocessor"]
    rf_classifier = best_rf.named_steps["classifier"]
    feature_names = get_feature_names(rf_preprocessor)
    importances = rf_classifier.feature_importances_
    feature_importance_list: List[Dict] = sorted(
        [
            {
                "feature": fname,
                "label": format_feature_label(fname),
                "importance": round(float(imp), 6),
            }
            for fname, imp in zip(feature_names, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Aggregate feature importances back to original raw features for overview
    base_features = numeric_cols + categorical_cols
    agg_importances: Dict[str, float] = {f: 0.0 for f in base_features}
    for item in feature_importance_list:
        fname = item["feature"]
        matched = False
        for base in base_features:
            if fname == base or fname.startswith(f"{base}_"):
                agg_importances[base] += item["importance"]
                matched = True
                break
        if not matched:
            agg_importances[fname] = agg_importances.get(fname, 0.0) + item["importance"]

    aggregated_feature_importance = sorted(
        [
            {
                "feature": f,
                "label": format_feature_label(f),
                "importance": round(float(v), 6),
            }
            for f, v in agg_importances.items()
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Generate risk distribution across the held-out test set (unseen records!)
    champ_test_probas = probas_map[champion_key]
    risk_counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for p in champ_test_probas:
        risk_counts[_classify_risk(float(p))] += 1

    # Save Logistic Regression coefficients summary (for metadata/transparency)
    lr_preprocessor = best_lr.named_steps["preprocessor"]
    lr_classifier = best_lr.named_steps["classifier"]
    lr_feature_names = get_feature_names(lr_preprocessor)
    lr_coefs = sorted(
        [
            {
                "feature": fname,
                "label": format_feature_label(fname),
                "coefficient": round(float(coef), 4),
            }
            for fname, coef in zip(lr_feature_names, lr_classifier.coef_[0])
        ],
        key=lambda x: abs(x["coefficient"]),
        reverse=True,
    )[:15]

    # Save models, preprocessor, and numeric scaler (compressed for GitHub compatibility <100MB)
    joblib.dump(best_lr, LOGISTIC_MODEL_PATH, compress=3)
    joblib.dump(best_rf, RANDOM_FOREST_MODEL_PATH, compress=3)
    champion_preprocessor = champion_pipe.named_steps["preprocessor"]
    joblib.dump(champion_preprocessor, PREPROCESSOR_PATH, compress=3)
    fitted_scaler = champion_preprocessor.named_transformers_["num"].named_steps["scaler"]
    joblib.dump(fitted_scaler, SCALER_PATH, compress=3)

    # Generate evaluation charts
    chart_paths = generate_evaluation_plots(
        eval_results=eval_results,
        y_test=y_test.values,
        probas_map=probas_map,
        feature_importances=feature_importance_list,
        output_dir=IMAGES_DIR,
    )

    # Build dataset analytics for dashboard
    dataset_analytics = _compute_dataset_analytics(cleaned_df, TARGET_COLUMN)
    dataset_analytics["risk_distribution"] = {
        "labels": ["Low Risk", "Medium Risk", "High Risk"],
        "counts": [
            risk_counts["Low Risk"],
            risk_counts["Medium Risk"],
            risk_counts["High Risk"],
        ],
        "scope": f"Held-out test set ({len(X_test):,} unseen records) scored by {champion_key.replace('_', ' ').title()}",
    }

    # Save training reference medians/means for lightweight deviation context in prediction UI
    reference_stats = {}
    for col in numeric_cols:
        reference_stats[col] = {
            "median": round(float(X_train[col].median()), 4),
            "mean": round(float(X_train[col].mean()), 4),
            "std": round(float(X_train[col].std()), 4),
        }

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "Public Credit Risk Dataset (credit_risk_dataset.csv)",
        "dataset_source_url": DATASET_SOURCE_URL,
        "dataset_kaggle_url": DATASET_KAGGLE_URL,
        "is_synthetic": raw_summary["is_synthetic"],
        "raw_summary": raw_summary,
        "cleaning_report": cleaning_report,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "smote_applied": use_smote,
        "champion_model": champion_key,
        "risk_thresholds": RISK_THRESHOLDS,
        "models": eval_results,
        "feature_importance_encoded": feature_importance_list[:20],
        "feature_importance_grouped": aggregated_feature_importance,
        "logistic_top_coefficients": lr_coefs,
        "dataset_analytics": dataset_analytics,
        "reference_stats": reference_stats,
        "chart_files": {k: Path(v).name for k, v in chart_paths.items()},
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved artifacts:")
    for p in [
        LOGISTIC_MODEL_PATH,
        RANDOM_FOREST_MODEL_PATH,
        PREPROCESSOR_PATH,
        SCALER_PATH,
        METADATA_PATH,
    ]:
        print(f"  - {p}")
    print("Saved evaluation charts:")
    for name, path in chart_paths.items():
        print(f"  - {name}: {path}")
    print("=" * 68)

    return metadata


if __name__ == "__main__":
    try:
        train_and_evaluate()
    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}", file=sys.stderr)
        sys.exit(1)
