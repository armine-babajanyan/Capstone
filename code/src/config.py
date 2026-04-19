"""Project-wide constants. Single source of truth for paths, labels, split years."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = ROOT / "data" / "processed_data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLEAN_CSV = DATA_PROCESSED / "df_model.csv"
SPLITS_CSV = DATA_PROCESSED / "splits.csv"

LABELS = ["crisis"]
ID_COLS = ["id_rssd", "year"]

# Feature-year boundaries. Row at year t has a label describing year t+1.
# The one-year gaps (2014, 2018) prevent training labels from leaking into
# validation/test features.
TRAIN_YEARS = (1978, 2012)
VAL_YEARS = (2014, 2017)
TEST_YEARS = (2019, 2023)

# Columns used to *construct* the label. Must never appear as features.
LABEL_COMPONENT_COLS = [
    "notice_flag", "occ_old_flag", "occ_new_flag",
    "fail_flag", "loss_flag", "critically_undercapitalized_flag",
    ]

RANDOM_SEED = 42
N_CV_FOLDS = 5
CV_GAP = 1
