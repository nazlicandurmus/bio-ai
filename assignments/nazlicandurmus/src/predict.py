"""CLI inference tool for tumor malignancy prediction with local feature explanations."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, DATASET_CSV_PATH, TARGET_NAMES


def _risk_tier(probability: float) -> str:
    """Categorize predicted malignancy probability into clinical triage tiers."""
    if probability >= 0.80:
        return "HIGH RISK (Immediate Pathologist Review)"
    if probability >= 0.35:
        return "BORDERLINE (Confirmatory Biopsy / Follow-up)"
    return "LOW RISK (Likely Benign)"


def predict_sample(sample_features: Dict[str, float], model_path: Path = BEST_MODEL_PATH) -> Dict[str, Any]:
    """Predict diagnosis and highlight features that deviate most from the benign baseline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python main.py' first."
        )

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    feature_names: List[str] = artifact["feature_names"]
    benign_medians: Dict[str, float] = artifact["benign_medians"]
    benign_stds: Dict[str, float] = artifact["benign_stds"]

    row_df = pd.DataFrame([{col: sample_features[col] for col in feature_names}])
    pred_class = int(pipeline.predict(row_df)[0])
    prob_malignant = float(pipeline.predict_proba(row_df)[0, 1])

    z_deviations = []
    for col in feature_names:
        val = float(row_df[col].iloc[0])
        z_score = (val - benign_medians[col]) / benign_stds[col]
        z_deviations.append({
            "feature": col,
            "value": round(val, 4),
            "benign_median": round(benign_medians[col], 4),
            "z_score_vs_benign": round(z_score, 2),
        })

    top_deviations = sorted(
        z_deviations,
        key=lambda item: abs(item["z_score_vs_benign"]),
        reverse=True,
    )[:5]

    return {
        "model_name": artifact["model_name"],
        "predicted_label": pred_class,
        "diagnosis": TARGET_NAMES[pred_class],
        "malignancy_probability": round(prob_malignant, 4),
        "risk_tier": _risk_tier(prob_malignant),
        "top_morphological_deviations": top_deviations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict breast FNA tumor malignancy with morphological explanations."
    )
    parser.add_argument("--csv", type=Path, default=DATASET_CSV_PATH, help="Path to CSV containing FNA features.")
    parser.add_argument("--row", type=int, default=0, help="Row index in the CSV to predict (default: 0).")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON file with a single sample dictionary.")
    args = parser.parse_args()

    if args.json is not None:
        with open(args.json, encoding="utf-8") as fh:
            sample = json.load(fh)
        actual_label = sample.get("diagnosis", "unknown")
    else:
        df = pd.read_csv(args.csv)
        row = df.iloc[args.row]
        actual_label = row.get("diagnosis", "unknown")
        sample = row.to_dict()

    result = predict_sample(sample)
    print(json.dumps({"actual_diagnosis": actual_label, **result}, indent=2))


if __name__ == "__main__":
    main()
