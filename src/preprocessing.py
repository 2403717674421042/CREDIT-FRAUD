"""Data loading, schema inspection, cleaning, and leakage-free preprocessing."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DEFAULT_RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    SYNTHETIC_FLAG_PATH,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)


def load_dataset(filepath: Path | str = DEFAULT_RAW_DATA_PATH) -> pd.DataFrame:
    """Load the credit risk CSV dataset with clear error handling."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Please download credit_risk_dataset.csv into dataset/raw/ "
            "(see README.md for download instructions)."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file '{path}' is empty.")
    return df


def is_synthetic_dataset() -> bool:
    """Return True if a synthetic fallback flag file is present."""
    return SYNTHETIC_FLAG_PATH.exists()


def inspect_dataset(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> Dict:
    """Return a structured summary of dataset shape, schema, nulls, and balance."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    missing_pct = {
        col: round(float(cnt / len(df) * 100), 2)
        for col, cnt in df.isna().sum().items()
    }
    target_counts = {}
    if target_col in df.columns:
        target_counts = {
            str(k): int(v) for k, v in df[target_col].value_counts(dropna=False).items()
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": target_counts,
        "is_synthetic": is_synthetic_dataset(),
    }


def detect_feature_schema(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> Tuple[List[str], List[str]]:
    """Automatically infer numeric and categorical input feature columns."""
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )
    feature_df = df.drop(columns=[target_col])
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric_cols, categorical_cols


def clean_dataset(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> Tuple[pd.DataFrame, Dict]:
    """Clean raw records without fitting any learned statistics (no leakage).

    Steps:
    1. Remove exact duplicate rows.
    2. Drop rows missing the target column.
    3. Remove physically impossible data-entry errors (e.g., age > 100,
       employment length > 60 years).
    4. Ensure target column is integer binary (0/1).
    5. Normalize string whitespace in categorical columns.
    """
    initial_rows = len(df)
    cleaned = df.copy()

    # Trim whitespace in object columns
    for col in cleaned.select_dtypes(include=["object"]).columns:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned[col] = cleaned[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        cleaned[col] = cleaned[col].astype("object")

    # Drop exact duplicates
    cleaned = cleaned.drop_duplicates()
    duplicates_removed = initial_rows - len(cleaned)

    # Drop missing target rows
    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    before_target_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=[target_col])
    missing_target_removed = before_target_drop - len(cleaned)

    # Remove obvious physically impossible outlier records
    outliers_removed = 0
    before_outliers = len(cleaned)
    if "person_age" in cleaned.columns:
        cleaned = cleaned[cleaned["person_age"].between(18, 100)]
    if "person_emp_length" in cleaned.columns:
        # Preserve NaN so median imputer handles missing values inside pipeline
        valid_emp = cleaned["person_emp_length"].isna() | (
            cleaned["person_emp_length"].between(0, 60)
        )
        cleaned = cleaned[valid_emp]
    if "person_income" in cleaned.columns:
        cleaned = cleaned[cleaned["person_income"] > 0]
    if "loan_amnt" in cleaned.columns:
        cleaned = cleaned[cleaned["loan_amnt"] > 0]
    outliers_removed = before_outliers - len(cleaned)

    # Ensure loan_percent_income exists if loan_amnt and person_income exist
    if (
        "loan_percent_income" not in cleaned.columns
        and "loan_amnt" in cleaned.columns
        and "person_income" in cleaned.columns
    ):
        cleaned["loan_percent_income"] = (
            cleaned["loan_amnt"] / cleaned["person_income"]
        ).round(4)

    # Convert binary target to int
    cleaned[target_col] = cleaned[target_col].astype(int)
    cleaned = cleaned.reset_index(drop=True)

    cleaning_report = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(duplicates_removed),
        "missing_target_removed": int(missing_target_removed),
        "impossible_outliers_removed": int(outliers_removed),
        "final_rows": int(len(cleaned)),
    }
    return cleaned, cleaning_report


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for imputation, scaling, and encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    if not transformers:
        raise ValueError("No numeric or categorical features detected.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract output feature names from a fitted ColumnTransformer."""
    names: List[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            encoder = transformer.named_steps.get("encoder")
            if encoder is not None and hasattr(encoder, "get_feature_names_out"):
                names.extend(encoder.get_feature_names_out(cols).tolist())
            else:
                names.extend(list(cols))
    return names


def split_and_save_dataset(
    cleaned_df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_splits: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split and optionally persist processed CSVs."""
    X = cleaned_df.drop(columns=[target_col])
    y = cleaned_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if save_splits:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(PROCESSED_DATA_PATH, index=False)

        train_df = X_train.copy()
        train_df[target_col] = y_train
        train_df.to_csv(TRAIN_DATA_PATH, index=False)

        test_df = X_test.copy()
        test_df[target_col] = y_test
        test_df.to_csv(TEST_DATA_PATH, index=False)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    raw_df = load_dataset()
    raw_summary = inspect_dataset(raw_df)
    print("=== RAW DATASET INSPECTION ===")
    print(f"Shape: {raw_summary['rows']} rows x {raw_summary['columns']} columns")
    print("Columns & Dtypes:")
    for col, dtype in raw_summary["dtypes"].items():
        miss = raw_summary["missing_counts"][col]
        print(f"  - {col:<28} {dtype:<10} missing={miss}")
    print(f"Duplicates: {raw_summary['duplicate_rows']}")
    print(f"Target distribution: {raw_summary['target_distribution']}")

    cleaned_df, report = clean_dataset(raw_df)
    print("\n=== CLEANING REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")

    X_train, X_test, y_train, y_test = split_and_save_dataset(cleaned_df)
    print(f"\nStratified split saved: train={len(X_train)}, test={len(X_test)}")
    print(f"Train default rate: {y_train.mean():.4f} | Test default rate: {y_test.mean():.4f}")
