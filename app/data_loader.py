"""
CarePredict - Data and Artifact Loader
Fast, cached loading of datasets, metadata, and benchmark results.
"""

import json
import pandas as pd
import streamlit as st
from app.config import (
    CLEANED_DATA_PATH,
    TRAIN_FEATURES_PATH,
    VAL_FEATURES_PATH,
    TEST_FEATURES_PATH,
    VAL_PREDICTIONS_PATH,
    FEATURE_METADATA_PATH,
    SHAP_GROUPED_PATH,
    THRESHOLD_COMPARISON_PATH,
    THRESHOLD_JSON_PATH,
)

def _require_artifact(path, generator_script: str):
    """Raises an actionable FileNotFoundError if a required runtime artifact is absent."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required artifact not found at '{path}'. "
            f"Run '{generator_script}' to generate it."
        )


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    """Loads full audited cleaned patient dataset (110,521 rows)."""
    _require_artifact(CLEANED_DATA_PATH, "steps/01_data_audit/step1_clean_and_save.py")
    df = pd.read_csv(CLEANED_DATA_PATH)
    df['scheduled_day'] = pd.to_datetime(df['scheduled_day'])
    df['appointment_day'] = pd.to_datetime(df['appointment_day'])
    # Derive lead_days if not already present
    if 'lead_days' not in df.columns:
        df['lead_days'] = (df['appointment_day'].dt.normalize() - df['scheduled_day'].dt.normalize()).dt.days
    return df

@st.cache_data(show_spinner=False)
def load_validation_features() -> pd.DataFrame:
    """Loads chronological validation feature dataset (20,539 rows)."""
    _require_artifact(VAL_FEATURES_PATH, "steps/03_feature_engineering/engineer_features.py")
    df = pd.read_csv(VAL_FEATURES_PATH)
    if 'scheduled_day' in df.columns:
        df['scheduled_day'] = pd.to_datetime(df['scheduled_day'])
    if 'appointment_day' in df.columns:
        df['appointment_day'] = pd.to_datetime(df['appointment_day'])
    return df

@st.cache_data(show_spinner=False)
def load_train_features() -> pd.DataFrame:
    """Loads chronological training feature dataset (63,532 rows)."""
    _require_artifact(TRAIN_FEATURES_PATH, "steps/03_feature_engineering/engineer_features.py")
    df = pd.read_csv(TRAIN_FEATURES_PATH)
    return df

@st.cache_data(show_spinner=False)
def load_all_engineered_features() -> pd.DataFrame:
    """Loads and concatenates all chronological engineered partitions (train + val + test)."""
    dfs = []
    for path in (TRAIN_FEATURES_PATH, VAL_FEATURES_PATH, TEST_FEATURES_PATH):
        _require_artifact(path, "steps/03_feature_engineering/engineer_features.py")
        dfs.append(pd.read_csv(path))
    return pd.concat(dfs, ignore_index=True)

@st.cache_data(show_spinner=False)
def load_validation_predictions() -> pd.DataFrame:
    """Loads saved validation predictions from the champion unweighted XGBoost model."""
    _require_artifact(
        VAL_PREDICTIONS_PATH,
        "steps/04_modeling/train_and_evaluate.py & steps/05_evaluation/evaluate_thresholds.py"
    )
    return pd.read_csv(VAL_PREDICTIONS_PATH)

@st.cache_data(show_spinner=False)
def load_feature_metadata() -> dict:
    """Loads the feature metadata catalog and split architecture."""
    _require_artifact(FEATURE_METADATA_PATH, "steps/03_feature_engineering/engineer_features.py")
    with open(FEATURE_METADATA_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

@st.cache_data(show_spinner=False)
def load_global_shap_importance() -> pd.DataFrame:
    """Loads precomputed probability-space global feature importance ranking."""
    _require_artifact(SHAP_GROUPED_PATH, "steps/06_shap_explainability/run_shap_analysis.py")
    return pd.read_csv(SHAP_GROUPED_PATH)

@st.cache_data(show_spinner=False)
def load_threshold_benchmarks() -> pd.DataFrame:
    """Loads Step 5 threshold cost comparison table."""
    _require_artifact(THRESHOLD_COMPARISON_PATH, "steps/05_evaluation/evaluate_thresholds.py")
    return pd.read_csv(THRESHOLD_COMPARISON_PATH)

@st.cache_data(show_spinner=False)
def load_threshold_cost_analysis() -> dict:
    """Loads Step 5 serialized threshold cost JSON analysis."""
    _require_artifact(THRESHOLD_JSON_PATH, "steps/05_evaluation/evaluate_thresholds.py")
    with open(THRESHOLD_JSON_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

