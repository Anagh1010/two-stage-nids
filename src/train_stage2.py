"""Phase 4A: Train benign-only Stage 2 anomaly detectors (PyTorch Autoencoder & Isolation Forest)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    ALL_CLASSES,
    MODELS_DIR,
    RESULTS_METRICS_DIR,
    ensure_dirs,
    get_torch_device,
    load_config,
    set_seed,
)
from src.metrics import compute_binary_metrics, measure_inference_latency
from src.models_torch import (
    compute_reconstruction_errors,
    save_torch_checkpoint,
    train_autoencoder,
)
from src.preprocessing import load_processed_splits

logger = logging.getLogger(__name__)


def _calibrate_benign_percentiles(
    val_benign_scores: np.ndarray,
    fpr_budgets: list[float],
) -> dict[str, float]:
    """Calibrate Stage 2 thresholds strictly on verified benign validation flows."""
    thresholds: dict[str, float] = {}
    for budget in fpr_budgets:
        pct = 100.0 * (1.0 - budget)
        key = f"fpr_{int(round(budget * 100))}pct"
        thresholds[key] = float(np.percentile(val_benign_scores, pct))
    return thresholds


def _evaluate_anomaly_detector(
    val_scores: np.ndarray,
    y_val_bin: np.ndarray,
    test_scores: np.ndarray,
    y_test_bin: np.ndarray,
    y_test_multi: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Evaluate an unsupervised anomaly detector globally and per attack family vs. Normal."""
    results: dict[str, Any] = {
        "thresholds": thresholds,
        "val_roc_auc": float(roc_auc_score(y_val_bin, val_scores)),
        "val_pr_auc": float(average_precision_score(y_val_bin, val_scores)),
        "test_roc_auc": float(roc_auc_score(y_test_bin, test_scores)),
        "test_pr_auc": float(average_precision_score(y_test_bin, test_scores)),
        "operating_points": {},
        "per_attack_vs_normal_test": {},
    }

    for key, thr in thresholds.items():
        results["operating_points"][key] = {
            "val": compute_binary_metrics(y_val_bin, val_scores, threshold=thr),
            "test": compute_binary_metrics(y_test_bin, test_scores, threshold=thr),
        }

    # Per-attack family AUROC, PR-AUC, and recall at 1%/2%/5% FPR vs Normal on test
    normal_mask = y_test_multi == 0
    normal_scores = test_scores[normal_mask]
    for cls_idx, cls_name in enumerate(ALL_CLASSES):
        if cls_idx == 0:
            continue
        atk_mask = y_test_multi == cls_idx
        atk_scores = test_scores[atk_mask]
        if len(atk_scores) == 0:
            continue
        y_pair = np.concatenate(
            [np.zeros(len(normal_scores), dtype=np.int64), np.ones(len(atk_scores), dtype=np.int64)]
        )
        s_pair = np.concatenate([normal_scores, atk_scores])
        entry: dict[str, Any] = {
            "support": int(len(atk_scores)),
            "roc_auc_vs_normal": float(roc_auc_score(y_pair, s_pair)),
            "pr_auc_vs_normal": float(average_precision_score(y_pair, s_pair)),
            "median_score": float(np.median(atk_scores)),
        }
        for key, thr in thresholds.items():
            entry[f"recall_{key}"] = float((atk_scores > thr).mean())
        results["per_attack_vs_normal_test"][cls_name] = entry

    return results


def run_stage2_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train benign-only Autoencoder and Isolation Forest, calibrate tau_S2, and save benchmarks."""
    ensure_dirs()
    seed = int(cfg["seed"])
    set_seed(seed)
    device = get_torch_device()
    logger.info("Stage 2 training using PyTorch device: %s", device)

    splits, _ = load_processed_splits()
    X_train = splits["X_train"]
    y_train_bin = splits["y_train_bin"]
    X_val = splits["X_val"]
    y_val_bin = splits["y_val_bin"]
    X_test = splits["X_test"]
    y_test_bin = splits["y_test_bin"]
    y_test_multi = splits["y_test_multi"]

    # Filter strictly to verified Normal flows
    X_train_benign = X_train[y_train_bin == 0]
    X_val_benign = X_val[y_val_bin == 0]
    logger.info(
        "Benign-only Stage 2 splits: train=%d flows, val=%d flows",
        len(X_train_benign),
        len(X_val_benign),
    )

    fpr_budgets = [float(b) for b in cfg["cascade"]["fpr_budgets"]]

    # ------------------------------------------------------------------
    # 1. PyTorch Bottleneck Autoencoder (Primary Stage 2)
    # ------------------------------------------------------------------
    logger.info("[1/2] Training PyTorch Bottleneck Autoencoder on benign flows...")
    t0 = time.perf_counter()
    hidden_dims = tuple(int(h) for h in cfg["stage2"]["ae_hidden_dims"])
    ae_model, ae_hist = train_autoencoder(
        X_train_benign=X_train_benign,
        X_val_benign=X_val_benign,
        hidden_dims=hidden_dims,
        epochs=int(cfg["stage2"]["ae_epochs"]),
        batch_size=int(cfg["stage2"]["ae_batch_size"]),
        lr=float(cfg["stage2"]["ae_lr"]),
        patience=int(cfg["stage2"]["ae_patience"]),
        device=device,
    )
    ae_train_sec = round(time.perf_counter() - t0, 2)

    ae_val_benign_mse = compute_reconstruction_errors(ae_model, X_val_benign, device=device)
    ae_val_mse = compute_reconstruction_errors(ae_model, X_val, device=device)
    ae_test_mse = compute_reconstruction_errors(ae_model, X_test, device=device)
    ae_thresholds = _calibrate_benign_percentiles(ae_val_benign_mse, fpr_budgets)

    ae_eval = _evaluate_anomaly_detector(
        ae_val_mse, y_val_bin, ae_test_mse, y_test_bin, y_test_multi, ae_thresholds
    )
    ae_eval["train_seconds"] = ae_train_sec
    ae_eval["benign_val_mse_stats"] = {
        "mean": float(np.mean(ae_val_benign_mse)),
        "median": float(np.median(ae_val_benign_mse)),
        "std": float(np.std(ae_val_benign_mse)),
        "p95": float(np.percentile(ae_val_benign_mse, 95)),
        "p98": float(np.percentile(ae_val_benign_mse, 98)),
        "p99": float(np.percentile(ae_val_benign_mse, 99)),
    }
    ae_latency = measure_inference_latency(
        lambda x: compute_reconstruction_errors(ae_model, x, device=device), X_test
    )
    ae_eval["latency_ms"] = ae_latency

    save_torch_checkpoint(
        MODELS_DIR / "autoencoder_stage2.pt",
        ae_model,
        {
            "input_dim": int(X_train.shape[1]),
            "hidden_dims": list(hidden_dims),
            "thresholds": ae_thresholds,
            "benign_val_mse_stats": ae_eval["benign_val_mse_stats"],
            "history": ae_hist,
        },
    )
    logger.info(
        "Autoencoder done in %.1fs | Val ROC-AUC=%.4f | Test ROC-AUC=%.4f | Test PR-AUC=%.4f | tau@2%%=%.5f",
        ae_train_sec,
        ae_eval["val_roc_auc"],
        ae_eval["test_roc_auc"],
        ae_eval["test_pr_auc"],
        ae_thresholds["fpr_2pct"],
    )

    # ------------------------------------------------------------------
    # 2. Isolation Forest (Baseline Stage 2)
    # ------------------------------------------------------------------
    logger.info("[2/2] Training Isolation Forest baseline on benign flows...")
    t0 = time.perf_counter()
    iforest = IsolationForest(
        n_estimators=int(cfg["stage2"]["iforest_n_estimators"]),
        contamination="auto",
        max_samples="auto",
        random_state=seed,
        n_jobs=-1,
    )
    iforest.fit(X_train_benign)
    if_train_sec = round(time.perf_counter() - t0, 2)

    # Higher score = more anomalous
    if_val_benign_scores = -iforest.decision_function(X_val_benign)
    if_val_scores = -iforest.decision_function(X_val)
    if_test_scores = -iforest.decision_function(X_test)
    if_thresholds = _calibrate_benign_percentiles(if_val_benign_scores, fpr_budgets)

    if_eval = _evaluate_anomaly_detector(
        if_val_scores, y_val_bin, if_test_scores, y_test_bin, y_test_multi, if_thresholds
    )
    if_eval["train_seconds"] = if_train_sec
    if_latency = measure_inference_latency(
        lambda x: -iforest.decision_function(x), X_test
    )
    if_eval["latency_ms"] = if_latency

    joblib.dump(
        {"model": iforest, "thresholds": if_thresholds},
        MODELS_DIR / "isoforest_stage2.joblib",
        compress=3,
    )
    logger.info(
        "Isolation Forest done in %.1fs | Val ROC-AUC=%.4f | Test ROC-AUC=%.4f | Test PR-AUC=%.4f",
        if_train_sec,
        if_eval["val_roc_auc"],
        if_eval["test_roc_auc"],
        if_eval["test_pr_auc"],
    )

    report = {
        "benign_train_rows": int(len(X_train_benign)),
        "benign_val_rows": int(len(X_val_benign)),
        "PyTorchAutoencoder": ae_eval,
        "IsolationForest": if_eval,
    }
    with open(RESULTS_METRICS_DIR / "stage2_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary_rows = []
    for name, d in [("PyTorchAutoencoder", ae_eval), ("IsolationForest", if_eval)]:
        op2 = d["operating_points"]["fpr_2pct"]["test"]
        op5 = d["operating_points"]["fpr_5pct"]["test"]
        summary_rows.append(
            {
                "Model": name,
                "Val_ROC_AUC": round(d["val_roc_auc"], 4),
                "Test_ROC_AUC": round(d["test_roc_auc"], 4),
                "Test_PR_AUC": round(d["test_pr_auc"], 4),
                "Test_Recall@2%ValFPR": round(op2["recall"], 4),
                "Test_FPR@2%ValFPR": round(op2["fpr"], 4),
                "Test_Recall@5%ValFPR": round(op5["recall"], 4),
                "Test_FPR@5%ValFPR": round(op5["fpr"], 4),
                "Single_Latency_ms": round(d["latency_ms"]["single_flow_median_ms"], 3),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        RESULTS_METRICS_DIR / "stage2_summary.csv", index=False
    )

    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train Stage 2 benign-only anomaly detectors.")
    parser.add_argument("--config", type=str, default="configs/final.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_stage2_training(cfg)


if __name__ == "__main__":
    main()
