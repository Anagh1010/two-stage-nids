"""Evaluation metrics suite, FPR-budget threshold tuning, and latency benchmarking."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import ALL_CLASSES


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute comprehensive binary intrusion detection metrics at a given threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = (
        float(average_precision_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),  # type: ignore[arg-type]
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),  # type: ignore[arg-type]
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),  # type: ignore[arg-type]
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "fpr": fpr,
        "detection_rate": tpr,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def tune_threshold_for_fpr(
    y_true_bin: np.ndarray,
    y_score: np.ndarray,
    max_fpr: float = 0.02,
) -> dict[str, float]:
    """Tune decision threshold strictly on validation scores to satisfy FPR <= max_fpr."""
    fprs, tprs, thresholds = roc_curve(y_true_bin, y_score)
    valid = np.where((fprs <= max_fpr) & np.isfinite(thresholds))[0]
    if len(valid) == 0:
        # Fallback to highest finite score + epsilon
        finite_thr = thresholds[np.isfinite(thresholds)]
        thr = float(finite_thr[0]) if len(finite_thr) > 0 else 0.99
        return {
            "target_fpr": float(max_fpr),
            "threshold": thr,
            "val_fpr": 0.0,
            "val_tpr": 0.0,
        }
    # Maximize TPR under FPR budget; break ties with lower FPR
    best_idx = valid[np.argmax(tprs[valid])]
    return {
        "target_fpr": float(max_fpr),
        "threshold": float(thresholds[best_idx]),
        "val_fpr": float(fprs[best_idx]),
        "val_tpr": float(tprs[best_idx]),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    classes: list[str] = ALL_CLASSES,
) -> dict[str, Any]:
    """Compute multiclass metrics, per-class PR-AUC, 10x10 CM, and derived binary metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    y_pred = np.argmax(y_probs, axis=1)
    n_classes = len(classes)
    labels = list(range(n_classes))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0  # type: ignore[arg-type]
    )

    per_class: dict[str, dict[str, Any]] = {}
    pr_aucs = []
    for idx, cls_name in enumerate(classes):
        y_bin_cls = (y_true == idx).astype(np.int64)
        if y_bin_cls.sum() > 0 and y_bin_cls.sum() < len(y_bin_cls):
            cls_pr_auc = float(average_precision_score(y_bin_cls, y_probs[:, idx]))
            pr_aucs.append(cls_pr_auc)
        else:
            cls_pr_auc = 0.0
        per_class[cls_name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "pr_auc": cls_pr_auc,
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    # Derived binary metrics from multiclass probabilities (Normal is index 0)
    y_true_bin = (y_true != 0).astype(np.int64)
    p_attack = 1.0 - y_probs[:, 0]
    derived_binary = compute_binary_metrics(y_true_bin, p_attack, threshold=0.50)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),  # type: ignore[arg-type]
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)  # type: ignore[arg-type]
        ),
        "macro_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classes": list(classes),
        "derived_binary": derived_binary,
    }


def measure_inference_latency(
    predict_fn: Callable[[np.ndarray], Any],
    X_sample: np.ndarray,
    n_single: int = 100,
    batch_size: int = 2000,
) -> dict[str, float]:
    """Measure single-flow (median/p95 ms) and batch (ms/flow) inference latency."""
    X_sub = np.asarray(X_sample[: max(n_single, batch_size)], dtype=np.float32)

    # Warmup
    _ = predict_fn(X_sub[:1])

    single_times_ms = []
    for i in range(min(n_single, len(X_sub))):
        row = X_sub[i : i + 1]
        t0 = time.perf_counter()
        _ = predict_fn(row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_n = min(batch_size, len(X_sub))
    t0 = time.perf_counter()
    _ = predict_fn(X_sub[:batch_n])
    batch_total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "single_flow_median_ms": float(np.median(single_times_ms)),
        "single_flow_p95_ms": float(np.percentile(single_times_ms, 95)),
        "batch_ms_per_flow": float(batch_total_ms / batch_n),
    }
