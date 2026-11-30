"""Project-wide configuration constants and filesystem paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_CSV_PATH = DATA_DIR / "breast_cancer_fna.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_tumor_classifier.joblib"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
BOOTSTRAP_JSON_PATH = REPORTS_DIR / "bootstrap_ci.json"
FEATURE_IMPORTANCE_CSV_PATH = REPORTS_DIR / "feature_importance.csv"
SLICE_ANALYSIS_CSV_PATH = REPORTS_DIR / "slice_error_analysis.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
BOOTSTRAP_ITERATIONS = 1000

# Clinical positive class: 1 = Malignant (cancerous), 0 = Benign
TARGET_NAMES = {0: "Benign", 1: "Malignant"}

KEY_MORPHOLOGY_FEATURES = [
    "mean_radius",
    "mean_texture",
    "mean_concavity",
    "mean_concave_points",
    "worst_radius",
    "worst_perimeter",
    "worst_area",
    "worst_concave_points",
]


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
