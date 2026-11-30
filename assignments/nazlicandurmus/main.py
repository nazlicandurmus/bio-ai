"""End-to-end entry point for the Bio-AI Tumor Morphology & Explainable ML project."""

import json

from src.data_loader import load_and_validate_data, split_train_test
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.predict import predict_sample
from src.train import train_and_benchmark


def main() -> None:
    print("=" * 72)
    print("Bio-AI: Tumor Nuclear Morphology & Explainable Machine Learning Pipeline")
    print("=" * 72)

    # 1. Load & validate biological dataset
    df, feature_cols, summary = load_and_validate_data(save_csv=True)
    print(
        f"[1/5] Dataset loaded: {summary.n_samples} biopsies x {summary.n_features} features "
        f"(Benign={summary.n_benign}, Malignant={summary.n_malignant}, "
        f"Missing={summary.missing_values}, Duplicates={summary.duplicate_rows}, "
        f"InvalidPhysical={summary.invalid_physical_rows})"
    )

    # 2. Exploratory Data Analysis (EDA)
    eda_info = run_eda(df, feature_cols)
    var1, var2 = eda_info["pca_explained_variance_pct"]
    print(f"[2/5] EDA figures saved to reports/figures/ (PCA PC1={var1:.1f}%, PC2={var2:.1f}%)")

    # 3. Leakage-free stratified split BEFORE fitting any preprocessing
    splits = split_train_test(df, feature_cols)
    print(
        f"[3/5] Stratified split: train={len(splits['x_train'])}, test={len(splits['x_test'])}"
    )

    # 4. 5-Fold Stratified CV & Test Benchmark
    metrics_payload, fitted_models, best_model_name = train_and_benchmark(
        splits["x_train"],
        splits["y_train"],
        splits["x_test"],
        splits["y_test"],
        save_artifacts=True,
    )
    best_metrics = metrics_payload["models"][best_model_name]
    print(
        f"[4/5] Best model (by 5-fold CV ROC-AUC): {best_model_name} | "
        f"Test Acc={best_metrics['test_accuracy']:.4f}, "
        f"Recall={best_metrics['test_recall']:.4f}, "
        f"F1={best_metrics['test_f1']:.4f}, "
        f"ROC-AUC={best_metrics['test_roc_auc']:.4f}"
    )

    # 5. Bootstrap CIs, Slice Error Analysis, XAI Biomarker Importance & Plots
    eval_summary = run_evaluation(
        metrics_payload,
        fitted_models,
        best_model_name,
        splits["x_test"],
        splits["y_test"],
    )
    roc_ci = eval_summary["bootstrap_ci"]["roc_auc"]
    print(
        f"[5/5] Evaluation complete | Bootstrap 95% CI ROC-AUC: "
        f"[{roc_ci['ci_95_low']:.4f}, {roc_ci['ci_95_high']:.4f}]"
    )

    # Demo prediction on a test-set biopsy sample
    sample_idx = splits["x_test"].index[0]
    sample_row = df.loc[sample_idx].to_dict()
    demo_pred = predict_sample(sample_row)
    print("\nSample Test Biopsy Prediction Demo:")
    print(
        json.dumps(
            {
                "sample_id": sample_row["sample_id"],
                "actual_diagnosis": sample_row["diagnosis"],
                **demo_pred,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
