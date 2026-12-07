# Two-Stage Cascaded Hybrid Network Intrusion Detection System (NIDS) with Explainable SOC Alert Dashboard

**Domain 6 — AI for Cybersecurity and Threat Intelligence (B.Tech Project)**

An end-to-end **additive two-stage cascaded NIDS** trained on the official **UNSW-NB15** benchmark (`175,341` training / `82,332` untouched official testing flows; 49 telemetry features → 201 transformed `float32` dimensions; duplicate-free `StratifiedGroupKFold` validation split):

- **Stage 1 (Known-Attack Classification):** Optuna-tuned **XGBoost** (benchmarked against Logistic Regression, Random Forest, LightGBM, PyTorch DeepMLP, and a controlled SMOTE ablation) classifying flows into `Normal` + 9 attack families with **TreeSHAP** per-alert explanations.
- **Stage 2 (Benign-Only Anomaly Safety Net & Relabeling):** **PyTorch Bottleneck Autoencoder** (benchmarked against Isolation Forest) trained strictly on `Normal` flows to catch unseen zero-days missed by Stage 1 and upgrade uncertain, high-MSE Stage 1 alerts to `UNKNOWN_ANOMALY` (with per-feature MSE explanations) without ever cancelling a Stage 1 alert.
- **Interactive 3-Tab SOC Prototype:** **Streamlit** dashboard (`app/soc_dashboard.py`) replaying untouched test flows with live threshold sliders ($\tau_{S1}$, $\tau_{\text{conf}}$, $\tau_{S2}$), Zero-Day `Backdoor` burst injection, per-alert XAI inspection, and full model benchmark + target-recalibration tables.

---

## What Is Committed vs. Ignored in Git

| Artifact | Committed in Git? | Notes |
|---|:---:|---|
| `data/raw/UNSW_NB15_{training,testing}-set.csv`, `NUSW-NB15_features.csv` | **Yes** (~46 MB) | Official UNSW-NB15 split included — **no external dataset download needed** |
| `data/processed/dashboard_replay_{standard,zeroday}.parquet` | **Yes** (~2.4 MB) | Precomputed replay + XAI caches for instant dashboard launch |
| `models/xgboost_stage1_zeroday_backdoor.joblib` | **Yes** (~5.7 MB) | Only model file required by `app/soc_dashboard.py` |
| `results/metrics/*` & `results/plots/*` | **Yes** (~2 MB) | All frozen benchmark tables, recalibration & zero-day CSVs/JSONs, and report figures |
| `models/preprocessor.joblib`, `xgboost_stage1.joblib`, `lightgbm_stage1.joblib`, `baselines_stage1.joblib` (133 MB), `mlp_stage1_*.pt`, `autoencoder_stage2.pt`, `isoforest_stage2.joblib` | **No** (`.gitignore`) | Excluded to keep repo light & under GitHub's 100 MB limit; regenerated automatically via `nids-full final` |
| `data/processed/splits.npz`, `test_raw.parquet`, `metadata.json` | **No** (`.gitignore`) | Fast-to-regenerate intermediates created in ~6 s by `src/preprocessing.py` |

---

## Replicating on Another Machine

### Checklist Before Running
1. **Python 3.12** (recommended `3.12.12` via `pyenv`, matching `.python-version`).
2. **macOS Apple Silicon only:** install OpenMP (`brew install libomp`) so `xgboost` and `lightgbm` load cleanly.
3. **~2 GB free disk space** & **8 GB+ RAM** (all training runs locally on CPU/MPS in ~10–12 minutes).

### Step 1: Clone & Set Up the Virtual Environment

```bash
git clone <your-repo-url>
cd btech-project

# macOS Apple Silicon only: ensure OpenMP is installed for XGBoost & LightGBM
brew install libomp

# Select Python 3.12.12 via pyenv (installs if missing, skips if already installed)
pyenv install -s 3.12.12
pyenv local 3.12.12

# Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2A: Launch the Dashboard Immediately (Zero Training Required)

Because `dashboard_replay_*.parquet`, `xgboost_stage1_zeroday_backdoor.joblib`, and `results/metrics/*` are already committed, you can view the live 3-tab SOC dashboard right away:

```bash
.venv/bin/streamlit run app/soc_dashboard.py
# or: source btp-commands.zsh && nids-dash
```

### Step 2B: Re-Run the Entire Pipeline From Scratch (Regenerates All Ignored Models & Splits)

Because the 3 official UNSW-NB15 CSVs are already in `data/raw/`, no dataset download is needed. Run everything in one command:

```zsh
source btp-commands.zsh
nids-full final          # Full reproduction (~10-12 min on Apple Silicon CPU)
# or: nids-smoke         # Fast end-to-end smoke test using configs/dev.yaml (~2 min)
```

Or run each stage **manually step-by-step**:

```bash
# 1. Leakage-free preprocessing (BOM-safe, swap-guarded, 7 flow ratios, StratifiedGroupKFold -> 201 dims)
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

### Step 3: Run Verification Tests & Terminal Metrics

```bash
# Run all 11 automated tests (requires Step 2B first so all model binaries exist locally)
.venv/bin/pytest -v

# Pretty-print all 6 benchmark, recalibration & zero-day CSV tables
source btp-commands.zsh && nids-metrics
```

---

## Project Structure

- `src/` — Modular data hygiene, preprocessing, PyTorch & GBDT training, additive cascade orchestration, zero-day evaluation, and XAI modules.
- `app/soc_dashboard.py` — Three-tab Streamlit SOC monitoring interface.
- `configs/` — Reproducible `dev.yaml` (fast smoke test) and `final.yaml` (full run) configs.
- `notebooks/01_eda_and_audit.ipynb` — Partition integrity, class shift, duplicate/overlap, unseen categories (`ACC`, `CLO`), and log1p skewness audit.
- `notebooks/02_error_analysis.ipynb` — Hard overlapping classes, Benign-vs-Fuzzers false alarms, global SHAP summary, LIME vs. TreeSHAP cross-check, and zero-day ROC/MSE plots.
- `results/metrics/` & `results/plots/` — Benchmark CSVs/JSONs and publication-ready figures.
- `tests/` — Automated pipeline & inference verification suite (`11/11` passing).
- `NIDS_Specification_And_Implementation.md` — Full technical specification, architecture blueprint, and verified experimental results.
