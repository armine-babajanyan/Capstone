#!/zsh
set -e  # Exit on error

echo "============================================================"
echo "Starting 18-Stage Capstone Pipeline at $(date '+%H:%M:%S')"
echo "============================================================"

# 1. Environment Setup
export PYTHONPATH=$PYTHONPATH:$(pwd)/code
mkdir -p results/figures results/tables results/metrics results/logs

# 1.1 Dependency Check
echo "Checking dependencies..."
python3 -m pip install -r requirements.txt --quiet
Rscript code/install_deps.R

# 2. R Markdown Stages (01–04)
STAGE=1
for f in code/01_data_exploration.Rmd code/02_data_cleaning.Rmd code/03_data_preparation.Rmd code/04_feature_target_eda.Rmd; do
    echo "[$(date '+%H:%M:%S')] [Stage $STAGE/18] Running: $f..."
    Rscript -e "rmarkdown::render('$f', quiet=TRUE)"
    STAGE=$((STAGE + 1))
done

# 3. Python Stages (05–18)
PYTHON_FILES=(
    code/05_splits.py
    code/06_baselines_logit_lasso.py
    code/07_mixed_effects_logit.py
    code/08_gee.py
    code/09_train_xgboost.py
    code/10_train_lightgbm.py
    code/11_train_rf.py
    code/12_calibration.py
    code/13_evaluation.py
    code/14_shap_analysis.py
    code/15_symmetry_test.py
    code/16_robustness.py
    code/17_global_interpretability.py
    code/18_symmetry_mirror_chart.py
)

for f in $PYTHON_FILES; do
    echo "[$(date '+%H:%M:%S')] [Stage $STAGE/18] Running: $f..."
    python3 "$f"
    STAGE=$((STAGE + 1))
done

echo "============================================================"
echo "Pipeline complete at $(date '+%H:%M:%S')!"
echo "Check 'results/' for figures and tables."
echo "============================================================"
