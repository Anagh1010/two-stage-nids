# Two-Stage Cascaded Hybrid Network Intrusion Detection System (NIDS) with Explainable SOC Alert Dashboard

**Domain 6 — AI for Cybersecurity and Threat Intelligence (B.Tech Project)**

An end-to-end **additive two-stage cascaded NIDS** trained on the official **UNSW-NB15** benchmark (`175,341` training / `82,332` untouched official testing flows; 49 telemetry features → 201 transformed `float32` dimensions):

- **Stage 1 (Known-Attack Classification):** Optuna-tuned **XGBoost** (benchmarked against Logistic Regression, Random Forest, LightGBM, PyTorch DeepMLP, and a controlled SMOTE ablation) classifying flows into `Normal` + 9 attack families with **TreeSHAP** per-alert explanations.
- **Stage 2 (Benign-Only Anomaly Safety Net & Relabeling):** **PyTorch Bottleneck Autoencoder** (benchmarked against Isolation Forest) trained strictly on `Normal` flows to catch unseen zero-days missed by Stage 1 and upgrade uncertain, high-MSE Stage 1 alerts to `UNKNOWN_ANOMALY` (with per-feature MSE explanations) without ever cancelling a Stage 1 alert.
- **Interactive 3-Tab SOC Prototype:** **Streamlit** dashboard (`app/soc_dashboard.py`) replaying untouched test flows with live threshold sliders ($\tau_{S1}$, $\tau_{\text{conf}}$, $\tau_{S2}$), Zero-Day `Backdoor` burst injection, per-alert XAI inspection, and full model benchmark + target-recalibration tables.

---

## Complete Reproduction Guide (From Scratch)

Because raw UNSW-NB15 CSVs and trained model binaries (`>100 MB`) are excluded via `.gitignore`, follow the steps below after cloning to download the dataset, regenerate every model and metric, and launch the dashboard.

### Step 1: Clone & Set Up Python 3.12 Environment

```bash
git clone <your-repo-url>
cd btech-project

# macOS Apple Silicon only: ensure OpenMP is installed for XGBoost & LightGBM
brew install libomp

# Select Python 3.12.12 via pyenv (install first if not already installed)
pyenv install 3.12.12
pyenv local 3.12.12

# Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Download the Official UNSW-NB15 Dataset

1. Download the official **UNSW-NB15** dataset from the Australian Centre for Cyber Security (UNSW Canberra):
   - Official source: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
   - *(Alternative mirror: Kaggle UNSW-NB15 — note that some Kaggle mirrors swap the training and testing filenames; our loader in `src/preprocessing.py` automatically detects and swaps them back via row-count assertions.)*
2. Place these **3 files** into `data/raw/`:
   ```text
   data/raw/
   ├── UNSW_NB15_training-set.csv   # 175,341 rows (official training partition)
   ├── UNSW_NB15_testing-set.csv    #  82,332 rows (official testing partition)
   └── NUSW-NB15_features.csv       # Official feature descriptions (used for XAI text)
   ```

### Step 3: Run the Full Pipeline to Regenerate All Models, Metrics & Caches

You can run the **entire pipeline in one command** using the shell helper:

```zsh
source btp-commands.zsh
nids-full final          # Full reproduction (~10-12 min on Apple Silicon CPU)
# or: nids-smoke         # Fast end-to-end smoke test using configs/dev.yaml (~2 min)
```

Or run each stage **manually step-by-step**:

```bash
# 1. Leakage-free preprocessing (BOM-safe, swap-guarded, 7 flow ratios, train-only fit -> 201 dims)
#    Produces: models/preprocessor.joblib, data/processed/{splits.npz, metadata.json, test_raw.parquet}
.venv/bin/python -m src.preprocessing --config configs/final.yaml

# 2. Stage 1 supervised models (LR, RF, Optuna XGBoost, LightGBM, PyTorch DeepMLP + SMOTE ablation)
#    Produces: models/{baselines,xgboost,lightgbm}_stage1.joblib, models/mlp_stage1_*.pt,
#              results/metrics/stage1_*.{csv,json}, results/metrics/smote_ablation.json
.venv/bin/python -m src.train_stage1 --config configs/final.yaml

# 3. Stage 2 benign-only anomaly detectors (PyTorch Autoencoder & Isolation Forest)
#    Produces: models/autoencoder_stage2.pt, models/isoforest_stage2.joblib,
#              results/metrics/stage2_*.{csv,json}
.venv/bin/python -m src.train_stage2 --config configs/final.yaml

# 4. Additive cascade, 50/50 target-domain recalibration & 4-family zero-day holdout suite
#    Produces: models/xgboost_stage1_zeroday_backdoor.joblib,
#              results/metrics/{cascade_evaluation.json, cascade_comparison.csv,
#                               target_recalibration.csv, zero_day_summary.csv}
.venv/bin/python -m src.evaluate_cascade --config configs/final.yaml

# 5. Precompute XAI (TreeSHAP + Stage 2 MSE) dashboard replay caches
#    Produces: data/processed/dashboard_replay_{standard,zeroday}.parquet
.venv/bin/python -m src.explain --config configs/final.yaml

# 6. Execute EDA & Error-Analysis notebooks in-place (regenerates results/plots/*.png)
.venv/bin/python -m src.run_notebook notebooks/01_eda_and_audit.ipynb
.venv/bin/python -m src.run_notebook notebooks/02_error_analysis.ipynb
```

### Step 4: Verify Tests & Launch the Dashboard

```bash
# Run all 10 automated tests (BOM/swap guards, zero leakage, <50ms latency, XAI, monotonicity)
.venv/bin/pytest -v

# Launch the 3-tab Interactive Streamlit SOC Alert Dashboard (http://localhost:8501)
.venv/bin/streamlit run app/soc_dashboard.py
```

*(If you sourced `btp-commands.zsh`, you can also use `nids-metrics` to pretty-print all benchmark CSV tables in your terminal, `nids-test` to run pytest, and `nids-dash` to launch the dashboard.)*

---

## Project Structure

- `src/` — Modular data hygiene, preprocessing, PyTorch & GBDT training, additive cascade orchestration, zero-day evaluation, and XAI modules.
- `app/soc_dashboard.py` — Three-tab Streamlit SOC monitoring interface.
- `configs/` — Reproducible `dev.yaml` (fast smoke test) and `final.yaml` (full run) configs.
- `notebooks/01_eda_and_audit.ipynb` — Partition integrity, class shift, duplicate/overlap, unseen categories (`ACC`, `CLO`), and log1p skewness audit.
- `notebooks/02_error_analysis.ipynb` — Hard overlapping classes, Benign-vs-Fuzzers false alarms, global SHAP summary, LIME vs. TreeSHAP cross-check, and zero-day ROC/MSE plots.
- `results/metrics/` & `results/plots/` — Benchmark CSVs/JSONs and publication-ready figures.
- `tests/` — Automated pipeline & inference verification suite (`10/10` passing).
- `NIDS_Specification_And_Implementation.md` — Full technical specification, architecture blueprint, and verified experimental results.
