"""Supplementary analysis: how Stage 1 false alarms depend on the sttl == 31 signature.

Run from the project root after the full pipeline has been executed:

    .venv/bin/python sttl_shortcut_analysis.py

It reads the saved Stage 1 XGBoost model, the cached splits, the raw test table and the
calibrated thresholds, then reports the share of Normal flows with sttl == 31 and the
false-positive rate of Stage 1 (P(Attack) = 1 - P(Normal)) for each group, on the
validation split and on the official test set. Nothing is retrained.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics"

SIGNATURE_VALUE = 31


def main() -> None:
    model = joblib.load(MODELS / "xgboost_stage1.joblib")["multiclass"]
    splits = np.load(PROCESSED / "splits.npz", allow_pickle=True)
    meta = json.load(open(PROCESSED / "metadata.json"))
    test_raw = pd.read_parquet(PROCESSED / "test_raw.parquet")
    cascade = json.load(open(METRICS / "cascade_evaluation.json"))
    tau_s1 = float(cascade["standard_cascade"]["fpr_2pct"]["tau_s1"])

    col = meta["transformed_feature_names"].index("sttl")

    # The preprocessing is deterministic, so sttl == 31 maps to one transformed value.
    mask_test_sig = test_raw["sttl"].to_numpy() == SIGNATURE_VALUE
    sig_values = np.unique(splits["X_test"][mask_test_sig][:, col])
    assert len(sig_values) == 1, "sttl == 31 should map to a single transformed value"
    sig_value = float(sig_values[0])

    results: dict[str, dict] = {}
    for name in ("train", "val", "test"):
        X = splits[f"X_{name}"]
        y = splits[f"y_{name}_multi"]
        has_sig = np.isclose(X[:, col], sig_value, atol=1e-5)
        p_attack = 1.0 - model.predict_proba(X)[:, 0]
        normal = y == 0
        row: dict[str, float | int] = {
            "normal_flows": int(normal.sum()),
            "share_normal_with_sttl31_pct": round(100 * (normal & has_sig).sum() / normal.sum(), 2),
            "attack_flows_with_sttl31": int(((~normal) & has_sig).sum()),
        }
        for label, thr in (("default_0.50", 0.50), (f"tau_s1_{tau_s1:.4f}", tau_s1)):
            alarm = p_attack >= thr
            row[f"fpr_all_normals_pct@{label}"] = round(100 * alarm[normal].mean(), 2)
            row[f"fpr_sttl31_pct@{label}"] = round(100 * alarm[normal & has_sig].mean(), 2)
            row[f"fpr_other_pct@{label}"] = round(100 * alarm[normal & ~has_sig].mean(), 2)
        results[name] = row

    for name, row in results.items():
        print(f"[{name}]")
        for key, value in row.items():
            print(f"   {key}: {value}")

    with open(METRICS / "sttl_shortcut_analysis.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved results/metrics/sttl_shortcut_analysis.json")


if __name__ == "__main__":
    main()
