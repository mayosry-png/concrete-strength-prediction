"""Project paths and shared constants."""
from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
REPORTS = REPO_ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = REPO_ROOT / "models"

RAW_DATA_FILE = DATA_RAW / "Concrete_Data.xls"
PROCESSED_DATA_FILE = DATA_PROCESSED / "concrete_clean.csv"
METRICS_FILE = REPORTS / "metrics.json"
MODEL_FILE = MODELS / "concrete_strength_model.joblib"

TARGET = "compressive_strength_mpa"

# Raw mix-design inputs, in kg per m^3 of concrete, plus curing age in days.
RAW_FEATURES = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]

# Columns that describe the mix itself (everything except age).
MIX_COMPONENTS = [c for c in RAW_FEATURES if c != "age"]

# Original UCI column headers -> short snake_case names.
COLUMN_MAP = {
    "Cement (component 1)(kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "blast_furnace_slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "fly_ash",
    "Water  (component 4)(kg in a m^3 mixture)": "water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "coarse_aggregate",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "fine_aggregate",
    "Age (day)": "age",
    "Concrete compressive strength(MPa, megapascals) ": TARGET,
}
