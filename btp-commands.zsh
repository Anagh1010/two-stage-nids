# --- B.Tech Project (Two-Stage Cascaded Hybrid NIDS + Explainable SOC Dashboard) ---
# Add this single line to your ~/.zshrc:
#   source "/Users/anaghbajpai/projects/btech-project/btp-commands.zsh"
#
# Uses the `nids-` prefix and `NIDS_DIR` so it never collides with `btp-*` commands
# from ~/projects/btech-major-project when both files are sourced in ~/.zshrc.

export NIDS_DIR="$HOME/projects/btech-project"

# Run any individual pipeline stage:
#   nids-step <preprocess|stage1|stage2|cascade|explain> [dev|final] [extra args, e.g. --resume]
nids-step() {
    local stage="${1:-}"
    local cfg="${2:-final}"
    shift 2 2>/dev/null || shift 1 2>/dev/null || true

    local mod=""
    case "$stage" in
        preprocess) mod="src.preprocessing" ;;
        stage1)     mod="src.train_stage1" ;;
        stage2)     mod="src.train_stage2" ;;
        cascade)    mod="src.evaluate_cascade" ;;
        explain)    mod="src.explain" ;;
        *)
            echo "Usage: nids-step <preprocess|stage1|stage2|cascade|explain> [dev|final] [extra args]"
            return 1
            ;;
    esac

    echo ">>> Running $stage ($mod) with configs/${cfg}.yaml $*"
    (
        cd "$NIDS_DIR" && \
        PYTORCH_ENABLE_MPS_FALLBACK=1 MPLCONFIGDIR=/tmp/mplconfig \
        .venv/bin/python -u -m "$mod" --config "configs/${cfg}.yaml" "$@"
    )
}

# Run the ENTIRE NIDS pipeline end-to-end (preprocess -> stage1 -> stage2 -> cascade -> explain -> notebooks -> tests):
#   nids-full [dev|final] [extra args passed to stage1, e.g. --resume]
nids-full() {
    local cfg="${1:-final}"
    shift 1 2>/dev/null || true
    echo "============================================================"
    echo ">>> Starting Full Hybrid NIDS Pipeline (config: ${cfg}.yaml)"
    echo "============================================================"
    nids-step preprocess "$cfg" && \
    nids-step stage1 "$cfg" "$@" && \
    nids-step stage2 "$cfg" && \
    nids-step cascade "$cfg" && \
    nids-step explain "$cfg" && \
    nids-notebooks && \
    nids-test && \
    echo ">>> Full Hybrid NIDS pipeline finished cleanly!"
}

# Re-execute both EDA and Error Analysis notebooks in-place (refreshes results/plots/*.png):
#   nids-notebooks
nids-notebooks() {
    echo ">>> Executing notebooks/01_eda_and_audit.ipynb and notebooks/02_error_analysis.ipynb..."
    (
        cd "$NIDS_DIR" && \
        MPLCONFIGDIR=/tmp/mplconfig .venv/bin/python -u -m src.run_notebook notebooks/01_eda_and_audit.ipynb && \
        MPLCONFIGDIR=/tmp/mplconfig .venv/bin/python -u -m src.run_notebook notebooks/02_error_analysis.ipynb
    )
}

# Launch the Interactive 3-Tab Streamlit SOC Alert Dashboard:
#   nids-dash [port]
nids-dash() {
    local port="${1:-8501}"
    echo ">>> Launching Hybrid NIDS SOC Dashboard on http://localhost:${port}"
    (cd "$NIDS_DIR" && .venv/bin/streamlit run app/soc_dashboard.py --server.port "$port")
}

# Run unit & integration test suite (data hygiene, leakage, schema, <50ms latency, XAI):
#   nids-test [extra pytest args]
nids-test() {
    (cd "$NIDS_DIR" && PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/pytest -v "$@")
}

# Print all key benchmark & zero-day summary tables right in the terminal:
#   nids-metrics
nids-metrics() {
    (
        cd "$NIDS_DIR"
        for f in \
            results/metrics/stage1_multiclass_summary.csv \
            results/metrics/stage1_binary_summary.csv \
            results/metrics/stage2_summary.csv \
            results/metrics/cascade_comparison.csv \
            results/metrics/target_recalibration.csv \
            results/metrics/zero_day_summary.csv; do
            if [[ -f "$f" ]]; then
                echo ""
                echo "=== $f ==="
                column -t -s, "$f"
            fi
        done
    )
}

# Open Jupyter Lab in the project's .venv:
#   nids-lab
nids-lab() {
    (cd "$NIDS_DIR" && .venv/bin/jupyter lab)
}

# Quick command reference:
nids-help() {
    cat <<'EOF'
Hybrid NIDS Project Commands (NIDS_DIR=$HOME/projects/btech-project):
  nids-cd                         Jump to project directory
  nids-dash [port]                Launch 3-tab Streamlit SOC Alert Dashboard (default 8501)
  nids-metrics                    Pretty-print all benchmark & zero-day CSV tables
  nids-test [pytest args]         Run full pytest suite (hygiene, leakage, latency, XAI)
  nids-step <stage> [dev|final]   Run one stage: preprocess | stage1 | stage2 | cascade | explain
  nids-full [dev|final]           Run the entire pipeline end-to-end + notebooks + tests
  nids-notebooks                  Re-execute EDA & Error Analysis notebooks and refresh plots
  nids-lab                        Open Jupyter Lab inside .venv
EOF
}

alias nids-cd='cd "$NIDS_DIR"'
alias nids-smoke='nids-full dev'
