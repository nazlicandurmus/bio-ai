"""Leakage-free model training, 5-fold cross-validation, and benchmark comparison."""

import json
import time
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    METRICS_JSON_PATH,
    RANDOM_STATE,
    ensure_directories,
)


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Construct end-to-end preprocessing + classifier pipelines to avoid data leakage."""
    def make_pipe(estimator: Any, scale: bool = True) -> Pipeline:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", estimator))
        return Pipeline(steps)

    return {
        "Naive Baseline (Majority)": make_pipe(DummyClassifier(strategy="most_frequent"), scale=False),
        "Logistic Regression": make_pipe(LogisticRegression(max_iter=2000, C=1.0, random_state=random_state)),
        "Random Forest": make_pipe(
            RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=random_state),
            scale=False,
        ),
        "SVM (RBF Kernel)": make_pipe(SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=random_state)),
        "Gradient Boosting": make_pipe(
            GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=random_state),
            scale=False,
        ),
        "Neural Network (MLP)": make_pipe(
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True, random_state=random_state)
        ),
    }


def _compute_specificity(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Compute true negative rate (specificity) from binary predictions."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def train_and_benchmark(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    save_artifacts: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Pipeline], str]:
    """Run 5-fold stratified CV and evaluate all candidate pipelines on the unseen test set."""
    ensure_directories()
    pipelines = build_candidate_pipelines()
    cv_splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results: Dict[str, Any] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, pipeline in pipelines.items():
        cv_scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv_splitter,
            scoring={
                "accuracy": "accuracy",
                "f1": "f1",
                "recall": "recall",
                "roc_auc": "roc_auc",
            },
            n_jobs=1,
        )

        t0 = time.perf_counter()
        pipeline.fit(x_train, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = pipeline.predict(x_test)
        y_prob = pipeline.predict_proba(x_test)[:, 1]
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        results[name] = {
            "cv_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(cv_scores["test_accuracy"])),
            "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
            "cv_f1_std": float(np.std(cv_scores["test_f1"])),
            "cv_recall_mean": float(np.mean(cv_scores["test_recall"])),
            "cv_roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(cv_scores["test_roc_auc"])),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "test_specificity": _compute_specificity(y_test, y_pred),
            "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            "test_pr_auc": float(average_precision_score(y_test, y_prob)),
            "test_brier_score": float(brier_score_loss(y_test, y_prob)),
            "confusion_matrix": cm,
            "train_time_ms": round(train_time_ms, 2),
            "inference_time_ms": round(infer_time_ms, 3),
        }
        fitted_models[name] = pipeline

    # Select best model strictly by 5-fold CV ROC-AUC, then CV F1 (no test-set peeking)
    non_baseline = [m for m in results if "Baseline" not in m]
    best_model_name = max(
        non_baseline,
        key=lambda m: (results[m]["cv_roc_auc_mean"], results[m]["cv_f1_mean"]),
    )

    payload = {
        "best_model": best_model_name,
        "selection_criterion": "5-fold Stratified CV ROC-AUC (tie-breaker: CV F1)",
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "models": results,
    }

    if save_artifacts:
        joblib.dump(
            {
                "model_name": best_model_name,
                "pipeline": fitted_models[best_model_name],
                "feature_names": list(x_train.columns),
                "benign_medians": x_train.loc[y_train == 0].median().to_dict(),
                "benign_stds": x_train.loc[y_train == 0].std().replace(0, 1.0).to_dict(),
            },
            BEST_MODEL_PATH,
        )
        with open(METRICS_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return payload, fitted_models, best_model_name
