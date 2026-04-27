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
TRAIN_YEARS = (1985, 2012)
VAL_YEARS = (2014, 2017)
TEST_YEARS = (2019, 2023)

# Columns used to *construct* the label. Must never appear as features.
LABEL_COMPONENT_COLS = [
    "notice_flag", "occ_old_flag", "occ_new_flag",
    "fail_flag", "critically_undercapitalized_flag"
    ]

RANDOM_SEED = 42
N_CV_FOLDS = 5
CV_GAP = 1

# Dollar-amount and count features with extreme right skew.
# These are log1p-transformed before standardization to compress
# the 25,000× max/median ratios that otherwise dominate linear models.
DOLLAR_COLS = [
    "assets", "equity", "ln_tot_gross", "deposits", "liab_tot",
    "cash", "securities", "llres", "fixed_ass", "oreo",
    "othbor_liab", "subdebt", "ytdnonint_inc", "ytdnonint_exp",
    "num_employees", "pop_total", "gdp",
    # Rolling standard deviations of dollar amounts inherit the same skew
    "equity_sd_3y", "assets_sd_3y", "loans_sd_3y", "deposits_sd_3y",
    "netinc_sd_3y",
    # Intra-year dynamics (quarterly dollar-amount volatilities)
    "assets_sd_intra", "loans_sd_intra", "deposits_sd_intra",
    "equity_sd_intra",
]

# Training samples from this year onward receive 2× weight.
# Helps the model focus on the modern banking regime (post-Basel II,
# post-Riegle-Neal) that is more representative of val/test conditions.
RECENCY_WEIGHT_YEAR = 2000
