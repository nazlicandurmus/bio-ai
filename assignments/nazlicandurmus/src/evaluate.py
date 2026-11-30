"""Model evaluation: bootstrap confidence intervals, slice error analysis, XAI, and plots."""

import json
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_JSON_PATH,
    FEATURE_IMPORTANCE_CSV_PATH,
    FIGURES_DIR,
    RANDOM_STATE,
    SLICE_ANALYSIS_CSV_PATH,
    ensure_directories,
)

sns.set_theme(style="whitegrid", context="notebook")


def compute_bootstrap_confidence_intervals(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    n_iterations: int = BOOTSTRAP_ITERATIONS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """Estimate 95% confidence intervals via non-parametric test-set bootstrapping."""
    rng = np.random.default_rng(random_state)
    y_true = y_test.to_numpy()
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]
    n_samples = len(y_true)

    metrics_boot: Dict[str, List[float]] = {
        "accuracy": [],
        "sensitivity_recall": [],
        "f1_score": [],
        "roc_auc": [],
        "pr_auc": [],
    }

    for _ in range(n_iterations):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_pred[idx]
        ypr = y_prob[idx]
        metrics_boot["accuracy"].append(float(accuracy_score(yt, yp)))
        metrics_boot["sensitivity_recall"].append(float(recall_score(yt, yp, zero_division=0)))
        metrics_boot["f1_score"].append(float(f1_score(yt, yp, zero_division=0)))
        metrics_boot["roc_auc"].append(float(roc_auc_score(yt, ypr)))
        metrics_boot["pr_auc"].append(float(average_precision_score(yt, ypr)))

    summary: Dict[str, Dict[str, float]] = {}
    for metric_name, values in metrics_boot.items():
        arr = np.asarray(values)
        summary[metric_name] = {
            "mean": float(np.mean(arr)),
            "ci_95_low": float(np.percentile(arr, 2.5)),
            "ci_95_high": float(np.percentile(arr, 97.5)),
        }
    return summary


def run_slice_error_analysis(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate diagnostic error rates across tumor nuclear size quartiles."""
    y_pred = model.predict(x_test)
    slice_df = pd.DataFrame({
        "mean_radius": x_test["mean_radius"].values,
        "y_true": y_test.values,
        "y_pred": y_pred,
    })
    slice_df["radius_quartile"] = pd.qcut(
        slice_df["mean_radius"],
        q=4,
        labels=["Q1 (Smallest)", "Q2 (Small-Med)", "Q3 (Med-Large)", "Q4 (Largest)"],
    )

    rows = []
    for quartile, grp in slice_df.groupby("radius_quartile", observed=False):
        fn = int(((grp["y_true"] == 1) & (grp["y_pred"] == 0)).sum())
        fp = int(((grp["y_true"] == 0) & (grp["y_pred"] == 1)).sum())
        rows.append({
            "radius_quartile": str(quartile),
            "n_samples": int(len(grp)),
            "malignant_count": int((grp["y_true"] == 1).sum()),
            "accuracy": round(float(accuracy_score(grp["y_true"], grp["y_pred"])), 4),
            "false_negatives": fn,
            "false_positives": fp,
        })
    result_df = pd.DataFrame(rows)
    result_df.to_csv(SLICE_ANALYSIS_CSV_PATH, index=False)
    return result_df


def compute_and_plot_feature_importance(
    best_model: Pipeline,
    fitted_models: Dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    best_model_name: str,
) -> pd.DataFrame:
    """Compute permutation importance for the best model and compare with linear weights."""
    perm = permutation_importance(
        best_model,
        x_test,
        y_test,
        n_repeats=30,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    df_imp = pd.DataFrame({
        "feature": list(x_test.columns),
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    })

    if "Logistic Regression" in fitted_models:
        lr_coef = fitted_models["Logistic Regression"].named_steps["classifier"].coef_[0]
        df_imp["logistic_std_coef"] = lr_coef

    if "Random Forest" in fitted_models:
        rf_imp = fitted_models["Random Forest"].named_steps["classifier"].feature_importances_
        df_imp["random_forest_gini"] = rf_imp

    df_imp = df_imp.sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
    df_imp.to_csv(FEATURE_IMPORTANCE_CSV_PATH, index=False)

    top_df = df_imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [f.replace("_", " ").title() for f in top_df["feature"]],
        top_df["permutation_importance_mean"],
        xerr=top_df["permutation_importance_std"],
        color="#264653",
        ecolor="#e76f51",
        capsize=3,
    )
    ax.set_xlabel("Mean ROC-AUC Drop When Feature Is Permuted (30 Repeats)")
    ax.set_title(f"Top 12 Diagnostic Biomarkers — Permutation Importance ({best_model_name})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)
    return df_imp


def _plot_model_comparison(metrics_payload: Dict[str, Any]) -> None:
    """Create grouped horizontal bar chart comparing test Accuracy, Recall, F1, and ROC-AUC."""
    records = []
    for name, m in metrics_payload["models"].items():
        records.append({
            "Model": name,
            "Accuracy": m["test_accuracy"],
            "Recall (Sensitivity)": m["test_recall"],
            "F1-Score": m["test_f1"],
            "ROC-AUC": m["test_roc_auc"],
        })
    comp_df = pd.DataFrame(records).melt(id_vars="Model", var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=comp_df, y="Model", x="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_xlim(0.0, 1.08)
    ax.set_title("Model Benchmark on Unseen Biopsy Test Set (20% Holdout)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=200)
    plt.close(fig)


def _plot_roc_pr_and_calibration(
    fitted_models: Dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot ROC curves, Precision-Recall curves, and probability calibration curves."""
    ml_models = {k: v for k, v in fitted_models.items() if "Baseline" not in k}

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5))
    for name, model in ml_models.items():
        y_prob = model.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        ax_pr.plot(rec, prec, lw=2, label=f"{name} (AP = {ap_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("ROC Curves — Malignancy Detection", fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_title("Precision-Recall Curves", fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_and_pr_curves.png", dpi=200)
    plt.close(fig)

    fig_cal, ax_cal = plt.subplots(figsize=(7.5, 6))
    ax_cal.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    for name, model in ml_models.items():
        y_prob = model.predict_proba(x_test)[:, 1]
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="uniform")
        ax_cal.plot(prob_pred, prob_true, marker="o", lw=1.8, label=name)
    ax_cal.set_xlabel("Mean Predicted Malignancy Probability")
    ax_cal.set_ylabel("Observed Fraction of Malignant Biopsies")
    ax_cal.set_title("Probability Calibration Reliability Diagram", fontweight="bold")
    ax_cal.legend(loc="upper left", fontsize=8.5)
    fig_cal.tight_layout()
    fig_cal.savefig(FIGURES_DIR / "calibration_curves.png", dpi=200)
    plt.close(fig_cal)


def _plot_confusion_matrices(
    fitted_models: Dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot confusion matrix grid for all candidate models."""
    names = list(fitted_models.keys())
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    labels = ["Benign", "Malignant"]

    for ax, name in zip(axes.flat, names):
        y_pred = fitted_models[name].predict(x_test)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(name, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices Across All Evaluated Models (n = 114 Test Biopsies)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def run_evaluation(
    metrics_payload: Dict[str, Any],
    fitted_models: Dict[str, Pipeline],
    best_model_name: str,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Run bootstrap CIs, slice analysis, XAI importance, and generate all evaluation plots."""
    ensure_directories()
    best_model = fitted_models[best_model_name]

    bootstrap_ci = compute_bootstrap_confidence_intervals(best_model, x_test, y_test)
    with open(BOOTSTRAP_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump({"model": best_model_name, "iterations": BOOTSTRAP_ITERATIONS, "ci_95": bootstrap_ci}, fh, indent=2)

    slice_df = run_slice_error_analysis(best_model, x_test, y_test)
    importance_df = compute_and_plot_feature_importance(
        best_model, fitted_models, x_test, y_test, best_model_name
    )

    _plot_model_comparison(metrics_payload)
    _plot_roc_pr_and_calibration(fitted_models, x_test, y_test)
    _plot_confusion_matrices(fitted_models, x_test, y_test)

    return {
        "bootstrap_ci": bootstrap_ci,
        "slice_analysis": slice_df.to_dict(orient="records"),
        "top_features": importance_df.head(5).to_dict(orient="records"),
    }
