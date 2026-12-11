"""
ROOTX – SmartFarm AI
Crop Recommendation ML Training Pipeline

Loads data/crop_recommendation.csv, cleans and validates records, performs EDA,
uses an 80:20 stratified train-test split with leak-free scikit-learn Pipelines,
trains and cross-validates four classifiers (Random Forest, Decision Tree, SVM, KNN),
evaluates them with Accuracy, Macro Precision, Macro Recall, Macro F1, and
Confusion Matrix, selects the best model, and persists artifacts with Joblib.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.rf_compat import get_random_forest_classifier
DATA_PATH = BASE_DIR / "data" / "crop_recommendation.csv"
MODELS_DIR = BASE_DIR / "models"

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"

# Physical & agronomic validity bounds used for data cleaning and UI validation
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 300.0),
    "P": (0.0, 300.0),
    "K": (0.0, 350.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 5000.0),
}


def load_and_clean_dataset(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load dataset, inspect missing/duplicate rows, and validate physical feature ranges."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Please place crop_recommendation.csv in data/."
        )

    raw_df = pd.read_csv(csv_path)
    expected_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    initial_rows = len(raw_df)
    null_counts = raw_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum().to_dict()
    df = raw_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    rows_after_nulls = len(df)

    # Normalize target crop labels
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()

    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    rows_after_dedup = len(df)

    # Range validation
    valid_mask = pd.Series(True, index=df.index)
    out_of_range_counts: dict[str, int] = {}
    for col, (low, high) in FEATURE_BOUNDS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        col_invalid = df[col].isnull() | (df[col] < low) | (df[col] > high)
        out_of_range_counts[col] = int(col_invalid.sum())
        valid_mask &= ~col_invalid

    df = df[valid_mask].reset_index(drop=True)

    cleaning_summary = {
        "initial_rows": int(initial_rows),
        "null_counts_before_drop": {k: int(v) for k, v in null_counts.items()},
        "rows_after_null_drop": int(rows_after_nulls),
        "duplicate_rows_removed": duplicate_count,
        "rows_after_dedup": int(rows_after_dedup),
        "out_of_range_removed": out_of_range_counts,
        "final_rows": int(len(df)),
        "num_crops": int(df[TARGET_COLUMN].nunique()),
        "crops": sorted(df[TARGET_COLUMN].unique().tolist()),
    }
    return df, cleaning_summary


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exploratory data analysis statistics from the cleaned dataset."""
    desc = df[FEATURE_COLUMNS].describe().round(4).to_dict()
    class_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    corr_matrix = df[FEATURE_COLUMNS].corr().round(4).to_dict()

    # Per-crop feature profiles (mean, min, max) used for soil/climate guidance & explainability
    crop_profiles: dict[str, dict[str, dict[str, float]]] = {}
    for crop, group in df.groupby(TARGET_COLUMN):
        crop_profiles[str(crop)] = {
            col: {
                "mean": round(float(group[col].mean()), 2),
                "std": round(float(group[col].std()), 2),
                "min": round(float(group[col].min()), 2),
                "max": round(float(group[col].max()), 2),
                "q25": round(float(group[col].quantile(0.25)), 2),
                "q75": round(float(group[col].quantile(0.75)), 2),
            }
            for col in FEATURE_COLUMNS
        }

    return {
        "feature_statistics": desc,
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "feature_correlations": corr_matrix,
        "crop_profiles": crop_profiles,
    }


def build_candidate_pipelines(random_state: int = 42) -> tuple[dict[str, Pipeline], str]:
    """Create leak-free scikit-learn pipelines for the four required classifiers."""
    rf_clf, rf_impl = get_random_forest_classifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=random_state,
    )
    pipelines = {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", rf_clf),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        criterion="gini",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    KNeighborsClassifier(
                        n_neighbors=5,
                        weights="distance",
                        metric="minkowski",
                    ),
                ),
            ]
        ),
    }
    return pipelines, rf_impl


def train_and_evaluate(
    csv_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full leak-free training, evaluation, model selection, and Joblib persistence."""
    models_dir.mkdir(parents=True, exist_ok=True)

    df, cleaning_summary = load_and_clean_dataset(csv_path)
    eda_summary = compute_eda_summary(df)

    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].copy()

    # 80:20 stratified split BEFORE fitting any preprocessing/encoders
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X,
        y_raw,
        test_size=0.20,
        stratify=y_raw,
        random_state=random_state,
    )

    # Fit LabelEncoder strictly on training labels
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = label_encoder.classes_.tolist()

    # Fit standalone scaler strictly on X_train to persist in preprocessing.pkl
    train_scaler = StandardScaler()
    train_scaler.fit(X_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pipelines, rf_impl = build_candidate_pipelines(random_state=random_state)

    model_results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for name, pipeline in pipelines.items():
        # Cross-validation strictly inside X_train/y_train so test set stays untouched
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
                "f1_macro": "f1_macro",
            },
            n_jobs=-1,
        )

        # Fit pipeline strictly on X_train, y_train
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

        # Evaluate on held-out 20% stratified test set
        y_pred = pipeline.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        test_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        test_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()
        cls_report = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        model_results[name] = {
            "test_accuracy": round(test_acc, 6),
            "test_precision_macro": round(test_prec, 6),
            "test_recall_macro": round(test_rec, 6),
            "test_f1_macro": round(test_f1, 6),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 6),
            "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 6),
            "cv_precision_macro_mean": round(float(np.mean(cv_scores["test_precision_macro"])), 6),
            "cv_recall_macro_mean": round(float(np.mean(cv_scores["test_recall_macro"])), 6),
            "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 6),
            "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 6),
            "confusion_matrix": cm,
            "per_class_report": cls_report,
        }

    # Select best model based on held-out test Macro F1, then CV Macro F1, then test accuracy
    best_model_name = max(
        model_results.keys(),
        key=lambda m: (
            model_results[m]["test_f1_macro"],
            model_results[m]["cv_f1_macro_mean"],
            model_results[m]["test_accuracy"],
        ),
    )
    best_pipeline = trained_pipelines[best_model_name]

    # Extract Random Forest feature importances (from trained RF pipeline on X_train)
    rf_pipeline = trained_pipelines["Random Forest"]
    rf_clf = rf_pipeline.named_steps["classifier"]
    rf_feature_importances = {
        feat: round(float(imp), 6)
        for feat, imp in zip(FEATURE_COLUMNS, rf_clf.feature_importances_)
    }

    # Persist best model and preprocessing artifacts with Joblib
    model_path = models_dir / "crop_recommendation_model.pkl"
    preproc_path = models_dir / "preprocessing.pkl"

    joblib.dump(best_pipeline, model_path)
    joblib.dump(
        {
            "label_encoder": label_encoder,
            "scaler": train_scaler,
            "feature_columns": FEATURE_COLUMNS,
            "feature_bounds": FEATURE_BOUNDS,
            "class_names": class_names,
            "best_model_name": best_model_name,
            "rf_pipeline": rf_pipeline,
            "rf_feature_importances": rf_feature_importances,
            "crop_profiles": eda_summary["crop_profiles"],
        },
        preproc_path,
    )

    metrics_payload = {
        "dataset_path": str(csv_path.relative_to(BASE_DIR)),
        "split_strategy": "80:20 Stratified Train-Test Split (random_state=42)",
        "cv_strategy": "5-Fold Stratified Cross-Validation on Training Set",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "class_names": class_names,
        "best_model_name": best_model_name,
        "rf_implementation": rf_impl,
        "rf_feature_importances": rf_feature_importances,
        "cleaning_summary": cleaning_summary,
        "eda_summary": eda_summary,
        "models": model_results,
    }

    with open(models_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Dataset rows (clean): {results['cleaning_summary']['final_rows']}")
    print(f"Best model selected: {results['best_model_name']}")
    print("\nModel Comparison (80:20 Stratified Split & 5-Fold CV):")
    for model_name, metrics in results["models"].items():
        print(
            f"  - {model_name:24s} | "
            f"Test Acc: {metrics['test_accuracy']:.4f} | "
            f"Macro P: {metrics['test_precision_macro']:.4f} | "
            f"Macro R: {metrics['test_recall_macro']:.4f} | "
            f"Macro F1: {metrics['test_f1_macro']:.4f} | "
            f"CV Acc: {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']:.4f})"
        )
    print("\nRandom Forest Feature Importances:")
    for feat, imp in sorted(
        results["rf_feature_importances"].items(), key=lambda x: x[1], reverse=True
    ):
        print(f"  - {feat:12s}: {imp:.4f}")
