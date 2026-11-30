"""Exploratory Data Analysis (EDA) for FNA tumor cell nuclei morphology."""

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, KEY_MORPHOLOGY_FEATURES, TARGET_NAMES, ensure_directories

sns.set_theme(style="whitegrid", context="notebook")
DIAGNOSIS_PALETTE = {"Benign": "#2a9d8f", "Malignant": "#e63946"}


def _plot_class_balance_and_missing(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """Plot diagnosis class balance and missing-value completeness check."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    counts = df["target"].map(TARGET_NAMES).value_counts()
    bars = axes[0].bar(
        counts.index,
        counts.values,
        color=[DIAGNOSIS_PALETTE[label] for label in counts.index],
        edgecolor="#222222",
        width=0.55,
    )
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_title("FNA Biopsy Diagnosis Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Patient Samples")
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    missing_counts = df[feature_cols].isna().sum()
    total_missing = int(missing_counts.sum())
    axes[1].barh(["Total Missing Values", "Valid Non-Null Cells"], [total_missing, df[feature_cols].size - total_missing], color=["#e76f51", "#457b9d"])
    axes[1].set_title(f"Dataset Completeness Audit ({len(df)} x {len(feature_cols)} cells)", fontweight="bold")
    axes[1].set_xlabel("Cell Count")
    for idx, val in enumerate([total_missing, df[feature_cols].size - total_missing]):
        axes[1].text(val + 150, idx, f"{val:,}", va="center", fontweight="bold")
    axes[1].set_xlim(0, df[feature_cols].size * 1.18)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_balance_and_missing.png", dpi=200)
    plt.close(fig)


def _plot_biomarker_distributions(df: pd.DataFrame) -> Dict[str, float]:
    """Compare key morphological biomarkers across Benign vs. Malignant biopsies."""
    plot_df = df.copy()
    plot_df["Diagnosis"] = plot_df["target"].map(TARGET_NAMES)

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    p_values: Dict[str, float] = {}

    for ax, feature in zip(axes.flat, KEY_MORPHOLOGY_FEATURES):
        benign_vals = plot_df.loc[plot_df["target"] == 0, feature]
        malig_vals = plot_df.loc[plot_df["target"] == 1, feature]
        _, p_val = mannwhitneyu(benign_vals, malig_vals, alternative="two-sided")
        p_values[feature] = float(p_val)

        sns.violinplot(
            data=plot_df,
            x="Diagnosis",
            y=feature,
            hue="Diagnosis",
            palette=DIAGNOSIS_PALETTE,
            legend=False,
            inner="quartile",
            ax=ax,
        )
        p_text = "p < 1e-10" if p_val < 1e-10 else f"p = {p_val:.2e}"
        ax.set_title(f"{feature.replace('_', ' ').title()}\n({p_text})", fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle("Nuclear Morphology Biomarker Distributions (Benign vs. Malignant)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "biomarker_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p_values


def _plot_correlation_heatmap(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """Plot Pearson correlation matrix for mean nuclear morphological descriptors."""
    mean_cols = [col for col in feature_cols if col.startswith("mean_")]
    corr = df[mean_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xticklabels([c.replace("mean_", "") for c in mean_cols], rotation=40, ha="right")
    ax.set_yticklabels([c.replace("mean_", "") for c in mean_cols], rotation=0)
    ax.set_title("Pearson Correlation Across Mean Nuclear Morphology Features", fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)


def _plot_pca_projection(df: pd.DataFrame, feature_cols: List[str]) -> List[float]:
    """Project 30-D morphological space onto 2D principal components for visualization."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[feature_cols])

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(x_scaled)

    pca_df = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "Diagnosis": df["target"].map(TARGET_NAMES),
    })

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Diagnosis",
        palette=DIAGNOSIS_PALETTE,
        alpha=0.80,
        s=55,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )
    var1, var2 = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"Principal Component 1 ({var1:.1f}% Variance Explained)")
    ax.set_ylabel(f"Principal Component 2 ({var2:.1f}% Variance Explained)")
    ax.set_title("2D PCA Projection of 30-Dimensional Tumor Cell Morphology", fontweight="bold")
    ax.legend(title="Biopsy Diagnosis", frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_tumor_clusters.png", dpi=200)
    plt.close(fig)
    return [float(var1), float(var2)]


def run_eda(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, object]:
    """Generate all exploratory figures and return statistical summary metadata."""
    ensure_directories()
    _plot_class_balance_and_missing(df, feature_cols)
    p_values = _plot_biomarker_distributions(df)
    _plot_correlation_heatmap(df, feature_cols)
    pca_variance = _plot_pca_projection(df, feature_cols)
    return {
        "mann_whitney_p_values": p_values,
        "pca_explained_variance_pct": pca_variance,
    }
