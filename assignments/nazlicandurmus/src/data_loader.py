"""Dataset loading, schema validation, and leakage-free splitting."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import DATASET_CSV_PATH, RANDOM_STATE, TEST_SIZE, ensure_directories


@dataclass(frozen=True)
class DataQualitySummary:
    """Summary statistics from schema and data integrity checks."""

    n_samples: int
    n_features: int
    n_benign: int
    n_malignant: int
    missing_values: int
    duplicate_rows: int
    invalid_physical_rows: int


def _normalize_feature_name(name: str) -> str:
    """Convert scikit-learn feature names into clean snake_case identifiers."""
    return name.strip().lower().replace(" ", "_")


def build_clean_dataframe() -> pd.DataFrame:
    """Load the Wisconsin Breast Cancer FNA dataset and normalize column names.

    In scikit-learn's original encoding, 0 represents malignant and 1 represents
    benign. Here we remap ``target`` so that ``1 = Malignant`` (clinical positive
    class) and ``0 = Benign``, ensuring sensitivity/recall directly measure
    malignant tumor detection.
    """
    bunch = load_breast_cancer(as_frame=True)
    raw_df = bunch.frame.copy()

    feature_rename = {
        col: _normalize_feature_name(col)
        for col in bunch.feature_names
    }
    raw_df = raw_df.rename(columns=feature_rename)

    # Invert sklearn target so 1 = Malignant, 0 = Benign
    raw_df["target"] = (raw_df["target"] == 0).astype(int)
    raw_df["diagnosis"] = raw_df["target"].map({0: "benign", 1: "malignant"})
    raw_df.insert(0, "sample_id", [f"FNA_{idx + 1:04d}" for idx in range(len(raw_df))])
    return raw_df


def load_and_validate_data(save_csv: bool = True) -> Tuple[pd.DataFrame, List[str], DataQualitySummary]:
    """Load dataset, run biological/schema sanity checks, and optionally persist CSV."""
    ensure_directories()
    df = build_clean_dataframe()

    feature_cols = [
        col for col in df.columns
        if col not in ("sample_id", "target", "diagnosis")
    ]

    missing_values = int(df[feature_cols + ["target"]].isna().sum().sum())
    duplicate_rows = int(df[feature_cols].duplicated().sum())

    # Physical morphological measurements (radius, perimeter, area) must be strictly positive
    positive_cols = [
        col for col in feature_cols
        if any(token in col for token in ("radius", "perimeter", "area"))
    ]
    invalid_physical_rows = int((df[positive_cols] <= 0).any(axis=1).sum())

    # Validate target completeness
    df = df.dropna(subset=["target"]).reset_index(drop=True)

    summary = DataQualitySummary(
        n_samples=len(df),
        n_features=len(feature_cols),
        n_benign=int((df["target"] == 0).sum()),
        n_malignant=int((df["target"] == 1).sum()),
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
        invalid_physical_rows=invalid_physical_rows,
    )

    if save_csv:
        df.to_csv(DATASET_CSV_PATH, index=False)

    return df, feature_cols, summary


def split_train_test(
    df: pd.DataFrame,
    feature_cols: List[str],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, pd.DataFrame | pd.Series]:
    """Create a stratified train/test split prior to any feature scaling."""
    x_data = df[feature_cols]
    y_data = df["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=test_size,
        stratify=y_data,
        random_state=random_state,
    )
    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
    }
