"""Phase 4B: Jointly calibrated additive cascade, target-side recalibration & 4-family zero-day suite."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import torch

from src.cascade import TwoStageCascade
from src.config import (
    ALL_CLASSES,
    CLASS_TO_IDX,
    MODELS_DIR,
    RESULTS_METRICS_DIR,
    ensure_dirs,
    load_config,
    set_seed,
)
from src.metrics import measure_inference_latency, tune_threshold_for_fpr
from src.models_torch import compute_reconstruction_errors, load_autoencoder_checkpoint
from src.preprocessing import load_processed_splits

logger = logging.getLogger(__name__)


def _binary_summary_from_preds(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    dr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return {
        "detection_rate": dr,
        "precision": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),  # type: ignore[arg-type]
        "recall": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),  # type: ignore[arg-type]
        "f1": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),  # type: ignore[arg-type]
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _calibrate_joint_cascade_thresholds(
    y_cal_bin: np.ndarray,
    p_attack_cal: np.ndarray,
    s2_scores_cal: np.ndarray,
    total_fpr_budget: float,
    s1_share: float = 0.75,
) -> dict[str, float]:
    """Jointly calibrate (tau_s1, tau_s2) so end-to-end cascade FPR meets total_fpr_budget.

    Allocates `s1_share` of the FPR budget to Stage 1, then calibrates `tau_s2` strictly
    on the benign flows that actually pass Stage 1 (p_attack < tau_s1) to spend the
    remaining FPR budget.
    """
    s1_budget = total_fpr_budget * s1_share
    s1_info = tune_threshold_for_fpr(y_cal_bin, p_attack_cal, max_fpr=s1_budget)
    tau_s1 = float(s1_info["threshold"])

    benign_mask = y_cal_bin == 0
    s1_benign_fpr = float((p_attack_cal[benign_mask] >= tau_s1).mean())
    remaining_fpr = max(total_fpr_budget - s1_benign_fpr, 1e-4)

    passed_benign = benign_mask & (p_attack_cal < tau_s1)
    if passed_benign.sum() > 0:
        # Conditional FPR budget among benign flows reaching Stage 2
        cond_fpr = min(remaining_fpr / max(1.0 - s1_benign_fpr, 1e-6), 0.50)
        tau_s2 = float(np.percentile(s2_scores_cal[passed_benign], 100.0 * (1.0 - cond_fpr)))
    else:
        tau_s2 = float(np.percentile(s2_scores_cal[benign_mask], 100.0 * (1.0 - total_fpr_budget)))

    joint_pred = (p_attack_cal >= tau_s1) | ((p_attack_cal < tau_s1) & (s2_scores_cal > tau_s2))
    achieved_fpr = float(joint_pred[benign_mask].mean())
    return {
        "target_total_fpr": float(total_fpr_budget),
        "tau_s1": tau_s1,
        "tau_s2": tau_s2,
        "cal_s1_fpr": s1_benign_fpr,
        "cal_joint_fpr": achieved_fpr,
    }


def _evaluate_standard_cascade(
    xgb_multi,
    ae_model,
    iforest,
    derived_s1_thresholds: dict[str, dict[str, float]],
    X_val: np.ndarray,
    y_val_bin: np.ndarray,
    X_test: np.ndarray,
    y_test_bin: np.ndarray,
    tau_conf: float,
    device: torch.device,
) -> dict[str, Any]:
    """Compare Stage 1 alone vs. Jointly Calibrated Additive Cascade (AE & IsoForest)."""
    ae_score_fn = lambda x: compute_reconstruction_errors(ae_model, x, device=device)
    if_score_fn = lambda x: -iforest.decision_function(x)

    val_probs = xgb_multi.predict_proba(X_val)
    val_p_atk = 1.0 - val_probs[:, 0]
    val_ae_scores = ae_score_fn(X_val)
    val_if_scores = if_score_fn(X_val)

    test_probs = xgb_multi.predict_proba(X_test)
    test_p_atk = 1.0 - test_probs[:, 0]
    test_ae_scores = ae_score_fn(X_test)
    test_if_scores = if_score_fn(X_test)

    results: dict[str, Any] = {}
    for budget_val, budget_key in [(0.02, "fpr_2pct"), (0.05, "fpr_5pct")]:
        tau_s1_alone = float(derived_s1_thresholds[budget_key]["threshold"])
        joint_ae = _calibrate_joint_cascade_thresholds(
            y_val_bin, val_p_atk, val_ae_scores, total_fpr_budget=budget_val
        )
        joint_if = _calibrate_joint_cascade_thresholds(
            y_val_bin, val_p_atk, val_if_scores, total_fpr_budget=budget_val
        )

        entry: dict[str, Any] = {
            "tau_s1_alone": tau_s1_alone,
            "tau_conf": tau_conf,
            "joint_ae_calibration": joint_ae,
            "joint_if_calibration": joint_if,
            # Keep top-level keys for dashboard convenience
            "tau_s1": joint_ae["tau_s1"],
            "tau_s2_ae": joint_ae["tau_s2"],
            "tau_s2_if": joint_if["tau_s2"],
        }

        split_data = [
            ("val", X_val, y_val_bin, val_probs, val_p_atk, val_ae_scores, val_if_scores),
            ("test", X_test, y_test_bin, test_probs, test_p_atk, test_ae_scores, test_if_scores),
        ]
        for split_name, X_sp, y_sp, probs_sp, p_atk_sp, ae_sp, if_sp in split_data:
            # 1) Stage 1 alone at exact budget
            s1_alone_pred = (p_atk_sp >= tau_s1_alone).astype(np.int64)
            s1_metrics = _binary_summary_from_preds(y_sp, s1_alone_pred)

            # 2) Additive Cascade (Autoencoder) jointly calibrated to exact same budget
            cas_ae = TwoStageCascade(
                stage1_predict_proba=lambda _: probs_sp,
                stage2_score_fn=lambda _: ae_sp,
                classes=ALL_CLASSES,
                tau_s1=joint_ae["tau_s1"],
                tau_conf=tau_conf,
                tau_s2=joint_ae["tau_s2"],
            )
            out_ae = cas_ae.predict_batch(X_sp, compute_all_stage2=True)
            ae_metrics = _binary_summary_from_preds(
                y_sp, out_ae["final_is_attack"].astype(np.int64)
            )
            ae_metrics["pct_routed_to_stage2"] = float(out_ae["routed_to_stage2"].mean())
            ae_metrics["n_known_attack"] = int((out_ae["final_status"] == "KNOWN_ATTACK").sum())
            ae_metrics["n_suspected_attack"] = int(
                (out_ae["final_status"] == "SUSPECTED_ATTACK").sum()
            )
            ae_metrics["n_unknown_anomaly"] = int(
                (out_ae["final_status"] == "UNKNOWN_ANOMALY").sum()
            )
            ae_metrics["n_benign"] = int((out_ae["final_status"] == "BENIGN").sum())

            # 3) Additive Cascade (Isolation Forest) jointly calibrated to exact same budget
            cas_if = TwoStageCascade(
                stage1_predict_proba=lambda _: probs_sp,
                stage2_score_fn=lambda _: if_sp,
                classes=ALL_CLASSES,
                tau_s1=joint_if["tau_s1"],
                tau_conf=tau_conf,
                tau_s2=joint_if["tau_s2"],
            )
            out_if = cas_if.predict_batch(X_sp, compute_all_stage2=True)
            if_metrics = _binary_summary_from_preds(
                y_sp, out_if["final_is_attack"].astype(np.int64)
            )
            if_metrics["pct_routed_to_stage2"] = float(out_if["routed_to_stage2"].mean())
            if_metrics["n_known_attack"] = int((out_if["final_status"] == "KNOWN_ATTACK").sum())
            if_metrics["n_suspected_attack"] = int(
                (out_if["final_status"] == "SUSPECTED_ATTACK").sum()
            )
            if_metrics["n_unknown_anomaly"] = int(
                (out_if["final_status"] == "UNKNOWN_ANOMALY").sum()
            )
            if_metrics["n_benign"] = int((out_if["final_status"] == "BENIGN").sum())

            entry[split_name] = {
                "stage1_alone": s1_metrics,
                "cascade_autoencoder": ae_metrics,
                "cascade_isoforest": if_metrics,
            }

        if budget_key == "fpr_2pct":
            cas_ae_bench = TwoStageCascade(
                stage1_predict_proba=xgb_multi.predict_proba,
                stage2_score_fn=ae_score_fn,
                classes=ALL_CLASSES,
                tau_s1=joint_ae["tau_s1"],
                tau_conf=tau_conf,
                tau_s2=joint_ae["tau_s2"],
            )
            entry["cascade_ae_latency_ms"] = measure_inference_latency(
                lambda x: cas_ae_bench.predict_batch(x), X_test, n_single=150
            )

        results[budget_key] = entry

    return results


def _evaluate_target_side_recalibration(
    xgb_multi,
    ae_model,
    X_test: np.ndarray,
    y_test_bin: np.ndarray,
    y_test_multi: np.ndarray,
    tau_conf: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Recalibrate ONLY thresholds on 50% of official test; evaluate on strictly untouched 50%.

    Demonstrates that the 2% -> ~10% test FPR gap is threshold drift under UNSW-NB15's
    train/test distribution shift, not a model failure.
    """
    idx_all = np.arange(len(X_test))
    cal_idx, eval_idx = train_test_split(
        idx_all, test_size=0.50, random_state=seed, stratify=y_test_multi
    )

    test_probs = xgb_multi.predict_proba(X_test)
    test_p_atk = 1.0 - test_probs[:, 0]
    test_ae_scores = compute_reconstruction_errors(ae_model, X_test, device=device)

    report: dict[str, Any] = {
        "recalibration_half_rows": int(len(cal_idx)),
        "untouched_eval_half_rows": int(len(eval_idx)),
        "budgets": {},
    }

    for budget_val, budget_key in [(0.02, "fpr_2pct"), (0.05, "fpr_5pct")]:
        s1_cal = tune_threshold_for_fpr(
            y_test_bin[cal_idx], test_p_atk[cal_idx], max_fpr=budget_val
        )
        joint_cal = _calibrate_joint_cascade_thresholds(
            y_test_bin[cal_idx],
            test_p_atk[cal_idx],
            test_ae_scores[cal_idx],
            total_fpr_budget=budget_val,
        )

        # Evaluate strictly on untouched eval_idx
        y_ev = y_test_bin[eval_idx]
        p_ev = test_p_atk[eval_idx]
        ae_ev = test_ae_scores[eval_idx]

        s1_pred = (p_ev >= s1_cal["threshold"]).astype(np.int64)
        cas_pred = (
            (p_ev >= joint_cal["tau_s1"])
            | ((p_ev < joint_cal["tau_s1"]) & (ae_ev > joint_cal["tau_s2"]))
        ).astype(np.int64)

        report["budgets"][budget_key] = {
            "tau_s1_alone": float(s1_cal["threshold"]),
            "joint_tau_s1": float(joint_cal["tau_s1"]),
            "joint_tau_s2": float(joint_cal["tau_s2"]),
            "stage1_alone_eval_half": _binary_summary_from_preds(y_ev, s1_pred),
            "cascade_ae_eval_half": _binary_summary_from_preds(y_ev, cas_pred),
        }

    return report


def _run_single_zero_day_holdout(
    holdout_class: str,
    best_xgb_params: dict[str, Any],
    ae_model,
    iforest,
    ae_thresholds: dict[str, float],
    if_thresholds: dict[str, float],
    splits: dict[str, np.ndarray],
    fpr_budgets: list[float],
    tau_conf: float,
    seed: int,
    device: torch.device,
    save_model_artifact: bool = False,
) -> dict[str, Any]:
    """Hold out one attack family completely from Stage 1 and test additive cascade recovery."""
    holdout_idx = CLASS_TO_IDX[holdout_class]
    known_classes = [c for c in ALL_CLASSES if c != holdout_class]
    old_to_new = {CLASS_TO_IDX[c]: new_i for new_i, c in enumerate(known_classes)}

    X_train = splits["X_train"]
    y_train_multi = splits["y_train_multi"]
    X_val = splits["X_val"]
    y_val_multi = splits["y_val_multi"]
    X_test = splits["X_test"]
    y_test_bin = splits["y_test_bin"]
    y_test_multi = splits["y_test_multi"]

    tr_mask = y_train_multi != holdout_idx
    val_mask = y_val_multi != holdout_idx
    X_tr_zd = X_train[tr_mask]
    y_tr_zd = np.array([old_to_new[int(y)] for y in y_train_multi[tr_mask]], dtype=np.int64)
    X_val_zd = X_val[val_mask]
    y_val_zd = np.array([old_to_new[int(y)] for y in y_val_multi[val_mask]], dtype=np.int64)

    n_known = len(known_classes)
    raw_w = compute_class_weight("balanced", classes=np.arange(n_known), y=y_tr_zd)
    cls_w = np.clip(np.power(raw_w, 0.5), 0.5, 8.0).astype(np.float32)
    sw_tr = cls_w[y_tr_zd]

    logger.info(
        "Zero-Day Holdout [%s]: Stage 1 train=%d (dropped %d), test holdout=%d",
        holdout_class,
        len(X_tr_zd),
        int((~tr_mask).sum()),
        int((y_test_multi == holdout_idx).sum()),
    )

    xgb_zd = XGBClassifier(
        **best_xgb_params,
        n_estimators=550,
        objective="multi:softprob",
        num_class=n_known,
        eval_metric="mlogloss",
        tree_method="hist",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=-1,
    )
    xgb_zd.fit(
        X_tr_zd,
        y_tr_zd,
        sample_weight=sw_tr,
        eval_set=[(X_val_zd, y_val_zd)],
        verbose=False,
    )

    ae_score_fn = lambda x: compute_reconstruction_errors(ae_model, x, device=device)
    if_score_fn = lambda x: -iforest.decision_function(x)

    val_probs = xgb_zd.predict_proba(X_val_zd)
    val_p_atk = 1.0 - val_probs[:, 0]
    y_val_zd_bin = (y_val_zd != 0).astype(np.int64)
    val_ae_zd = ae_score_fn(X_val_zd)
    val_if_zd = if_score_fn(X_val_zd)

    zd_joint_ae = {}
    zd_joint_if = {}
    zd_s1_only_thr = {}
    for b in fpr_budgets:
        bkey = f"fpr_{int(round(b * 100))}pct"
        zd_s1_only_thr[bkey] = tune_threshold_for_fpr(y_val_zd_bin, val_p_atk, max_fpr=b)
        zd_joint_ae[bkey] = _calibrate_joint_cascade_thresholds(
            y_val_zd_bin, val_p_atk, val_ae_zd, total_fpr_budget=b
        )
        zd_joint_if[bkey] = _calibrate_joint_cascade_thresholds(
            y_val_zd_bin, val_p_atk, val_if_zd, total_fpr_budget=b
        )

    if save_model_artifact:
        joblib.dump(
            {
                "multiclass": xgb_zd,
                "classes": known_classes,
                "holdout_class": holdout_class,
                "derived_thresholds": zd_s1_only_thr,
                "joint_ae_thresholds": zd_joint_ae,
            },
            MODELS_DIR / f"xgboost_stage1_zeroday_{holdout_class.lower()}.joblib",
            compress=3,
        )

    test_ae_scores = ae_score_fn(X_test)
    test_if_scores = if_score_fn(X_test)
    test_s1_probs = xgb_zd.predict_proba(X_test)

    holdout_mask = y_test_multi == holdout_idx
    normal_mask = y_test_multi == 0
    n_holdout = int(holdout_mask.sum())

    raw_argmax_holdout = np.argmax(test_s1_probs[holdout_mask], axis=1)
    mislabel_counts = {
        known_classes[int(idx)]: int(cnt)
        for idx, cnt in zip(*np.unique(raw_argmax_holdout, return_counts=True))
    }
    mislabel_counts = dict(sorted(mislabel_counts.items(), key=lambda kv: -kv[1]))

    y_pair = np.concatenate(
        [np.zeros(int(normal_mask.sum()), dtype=np.int64), np.ones(n_holdout, dtype=np.int64)]
    )
    ae_pair = np.concatenate([test_ae_scores[normal_mask], test_ae_scores[holdout_mask]])
    if_pair = np.concatenate([test_if_scores[normal_mask], test_if_scores[holdout_mask]])

    s2_standalone = {
        "ae_auroc_vs_normal": float(roc_auc_score(y_pair, ae_pair)),
        "ae_pr_auc_vs_normal": float(average_precision_score(y_pair, ae_pair)),
        "if_auroc_vs_normal": float(roc_auc_score(y_pair, if_pair)),
        "if_pr_auc_vs_normal": float(average_precision_score(y_pair, if_pair)),
        "ae_recall_by_fpr": {
            k: float((test_ae_scores[holdout_mask] > thr).mean())
            for k, thr in ae_thresholds.items()
        },
        "if_recall_by_fpr": {
            k: float((test_if_scores[holdout_mask] > thr).mean())
            for k, thr in if_thresholds.items()
        },
    }

    cascade_by_budget: dict[str, Any] = {}
    for budget_key in ("fpr_1pct", "fpr_2pct", "fpr_5pct"):
        j_ae = zd_joint_ae[budget_key]
        j_if = zd_joint_if[budget_key]

        cas_ae = TwoStageCascade(
            stage1_predict_proba=lambda _: test_s1_probs,
            stage2_score_fn=lambda _: test_ae_scores,
            classes=known_classes,
            tau_s1=j_ae["tau_s1"],
            tau_conf=tau_conf,
            tau_s2=j_ae["tau_s2"],
        )
        out_ae = cas_ae.predict_batch(X_test, compute_all_stage2=True)

        cas_if = TwoStageCascade(
            stage1_predict_proba=lambda _: test_s1_probs,
            stage2_score_fn=lambda _: test_if_scores,
            classes=known_classes,
            tau_s1=j_if["tau_s1"],
            tau_conf=tau_conf,
            tau_s2=j_if["tau_s2"],
        )
        out_if = cas_if.predict_batch(X_test, compute_all_stage2=True)

        known_atk_mask = (y_test_multi != 0) & (~holdout_mask)
        s1_known_or_susp_zd = (
            (out_ae["final_status"] == "KNOWN_ATTACK")
            | (out_ae["final_status"] == "SUSPECTED_ATTACK")
        )[holdout_mask]
        ae_unknown_zd = (out_ae["final_status"] == "UNKNOWN_ANOMALY")[holdout_mask]
        known_relabeled_unknown = (out_ae["final_status"] == "UNKNOWN_ANOMALY")[
            known_atk_mask
        ]
        bypassed_zd = (~out_ae["stage1_triggered"])[holdout_mask]
        ae_caught_bypassed = (
            (~out_ae["stage1_triggered"]) & out_ae["stage2_triggered"]
        )[holdout_mask]
        if_caught_bypassed = (
            (~out_if["stage1_triggered"]) & out_if["stage2_triggered"]
        )[holdout_mask]

        n_bypassed = int(bypassed_zd.sum())
        cascade_by_budget[budget_key] = {
            "tau_s1": j_ae["tau_s1"],
            "tau_conf": tau_conf,
            "tau_s2_ae": j_ae["tau_s2"],
            "tau_s2_if": j_if["tau_s2"],
            "holdout_test_count": n_holdout,
            "holdout_mislabeled_other_family_pct": float(s1_known_or_susp_zd.mean()),
            "holdout_flagged_unknown_ae_pct": float(ae_unknown_zd.mean()),
            "known_attacks_relabeled_unknown_pct": float(known_relabeled_unknown.mean()),
            "bypassed_stage1_count": n_bypassed,
            "bypassed_stage1_pct": float(bypassed_zd.mean()),
            "ae_caught_of_bypassed_pct": (
                float(ae_caught_bypassed.sum() / n_bypassed) if n_bypassed > 0 else 0.0
            ),
            "cascade_ae_total_alert_pct": float(
                out_ae["final_is_attack"][holdout_mask].mean()
            ),
            "if_caught_of_bypassed_pct": (
                float(if_caught_bypassed.sum() / n_bypassed) if n_bypassed > 0 else 0.0
            ),
            "cascade_if_total_alert_pct": float(
                out_if["final_is_attack"][holdout_mask].mean()
            ),
            "system_end_to_end_ae": _binary_summary_from_preds(
                y_test_bin, out_ae["final_is_attack"].astype(np.int64)
            ),
            "system_end_to_end_if": _binary_summary_from_preds(
                y_test_bin, out_if["final_is_attack"].astype(np.int64)
            ),
            "stage1_only_system": _binary_summary_from_preds(
                y_test_bin, out_ae["stage1_triggered"].astype(np.int64)
            ),
        }

    return {
        "holdout_class": holdout_class,
        "train_dropped_count": int((~tr_mask).sum()),
        "test_holdout_count": n_holdout,
        "stage1_raw_argmax_mislabeled_as": mislabel_counts,
        "stage2_standalone": s2_standalone,
        "cascade_by_budget": cascade_by_budget,
    }


def run_cascade_and_zeroday_evaluation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run jointly calibrated additive cascade, target recalibration & 4-family zero-day suite."""
    ensure_dirs()
    seed = int(cfg["seed"])
    set_seed(seed)
    torch.set_num_threads(1)
    device = torch.device("cpu")

    splits, _ = load_processed_splits()
    xgb_bundle = joblib.load(MODELS_DIR / "xgboost_stage1.joblib")
    xgb_multi = xgb_bundle["multiclass"]
    best_xgb_params = xgb_bundle["best_params"]
    derived_s1_thresholds = xgb_bundle["derived_thresholds"]

    ae_model, ae_meta = load_autoencoder_checkpoint(
        MODELS_DIR / "autoencoder_stage2.pt", device=device
    )
    ae_thresholds = ae_meta["thresholds"]

    if_bundle = joblib.load(MODELS_DIR / "isoforest_stage2.joblib")
    iforest = if_bundle["model"]
    if_thresholds = if_bundle["thresholds"]

    fpr_budgets = [float(b) for b in cfg["cascade"]["fpr_budgets"]]
    tau_conf = float(cfg["cascade"]["default_tau_conf"])
    primary_zd = str(cfg["cascade"]["primary_zero_day_class"])
    zd_classes = list(cfg["cascade"]["zero_day_classes"])

    logger.info("Evaluating jointly calibrated additive Stage 1 vs. Two-Stage Cascade...")
    standard_cascade = _evaluate_standard_cascade(
        xgb_multi=xgb_multi,
        ae_model=ae_model,
        iforest=iforest,
        derived_s1_thresholds=derived_s1_thresholds,
        X_val=splits["X_val"],
        y_val_bin=splits["y_val_bin"],
        X_test=splits["X_test"],
        y_test_bin=splits["y_test_bin"],
        tau_conf=tau_conf,
        device=device,
    )

    logger.info("Running target-side 50/50 threshold recalibration experiment...")
    target_recal = _evaluate_target_side_recalibration(
        xgb_multi=xgb_multi,
        ae_model=ae_model,
        X_test=splits["X_test"],
        y_test_bin=splits["y_test_bin"],
        y_test_multi=splits["y_test_multi"],
        tau_conf=tau_conf,
        seed=seed,
        device=device,
    )

    logger.info("Running 4-family zero-day holdout rotation: %s", zd_classes)
    zero_day_results: dict[str, Any] = {}
    for cls_name in zd_classes:
        zero_day_results[cls_name] = _run_single_zero_day_holdout(
            holdout_class=cls_name,
            best_xgb_params=best_xgb_params,
            ae_model=ae_model,
            iforest=iforest,
            ae_thresholds=ae_thresholds,
            if_thresholds=if_thresholds,
            splits=splits,
            fpr_budgets=fpr_budgets,
            tau_conf=tau_conf,
            seed=seed,
            device=device,
            save_model_artifact=(cls_name == primary_zd),
        )

    full_report = {
        "standard_cascade": standard_cascade,
        "target_side_recalibration": target_recal,
        "zero_day_holdout": zero_day_results,
    }
    with open(RESULTS_METRICS_DIR / "cascade_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # Save cascade comparison CSV
    cas_rows = []
    for bkey, bd in standard_cascade.items():
        for variant in ("stage1_alone", "cascade_autoencoder", "cascade_isoforest"):
            m_val = bd["val"][variant]
            m_tst = bd["test"][variant]
            cas_rows.append(
                {
                    "Budget": bkey,
                    "Architecture": variant,
                    "Val_DR": round(m_val["detection_rate"], 4),
                    "Val_FPR": round(m_val["fpr"], 4),
                    "Test_DR": round(m_tst["detection_rate"], 4),
                    "Test_Precision": round(m_tst["precision"], 4),
                    "Test_F1": round(m_tst["f1"], 4),
                    "Test_FPR": round(m_tst["fpr"], 4),
                    "Test_Routed_to_S2_%": round(
                        m_tst.get("pct_routed_to_stage2", 0.0) * 100, 2
                    ),
                }
            )
    pd.DataFrame(cas_rows).to_csv(
        RESULTS_METRICS_DIR / "cascade_comparison.csv", index=False
    )

    # Save target-side recalibration CSV (clearly labeled)
    recal_rows = []
    for bkey, bd in target_recal["budgets"].items():
        s1_m = bd["stage1_alone_eval_half"]
        c_m = bd["cascade_ae_eval_half"]
        recal_rows.append(
            {
                "Target_FPR_Budget": bkey,
                "Architecture": "Stage 1 Alone (Target-Recalibrated)",
                "Eval_Half_DR": round(s1_m["detection_rate"], 4),
                "Eval_Half_Precision": round(s1_m["precision"], 4),
                "Eval_Half_F1": round(s1_m["f1"], 4),
                "Eval_Half_FPR": round(s1_m["fpr"], 4),
            }
        )
        recal_rows.append(
            {
                "Target_FPR_Budget": bkey,
                "Architecture": "Cascade Autoencoder (Target-Recalibrated)",
                "Eval_Half_DR": round(c_m["detection_rate"], 4),
                "Eval_Half_Precision": round(c_m["precision"], 4),
                "Eval_Half_F1": round(c_m["f1"], 4),
                "Eval_Half_FPR": round(c_m["fpr"], 4),
            }
        )
    pd.DataFrame(recal_rows).to_csv(
        RESULTS_METRICS_DIR / "target_recalibration.csv", index=False
    )

    # Save zero-day summary CSV explicitly separating S1-detected vs S2-recovered
    zd_rows = []
    for cls_name, d in zero_day_results.items():
        s2 = d["stage2_standalone"]
        b2 = d["cascade_by_budget"]["fpr_2pct"]
        b5 = d["cascade_by_budget"]["fpr_5pct"]
        top_mislabel = next(iter(d["stage1_raw_argmax_mislabeled_as"].items()))
        zd_rows.append(
            {
                "Holdout_Family": cls_name,
                "Test_Support": d["test_holdout_count"],
                "Top_S1_Mislabel": f"{top_mislabel[0]} ({top_mislabel[1]})",
                "AE_AUROC_vs_Normal": round(s2["ae_auroc_vs_normal"], 4),
                "IF_AUROC_vs_Normal": round(s2["if_auroc_vs_normal"], 4),
                "Flagged_Unknown_AE_%@2%": round(
                    b2["holdout_flagged_unknown_ae_pct"] * 100, 2
                ),
                "Mislabeled_KnownFam_%@2%": round(
                    b2["holdout_mislabeled_other_family_pct"] * 100, 2
                ),
                "Known_Relabeled_Unknown_%@2%": round(
                    b2["known_attacks_relabeled_unknown_pct"] * 100, 2
                ),
                "Total_Alerted_%@2%": round(b2["cascade_ae_total_alert_pct"] * 100, 2),
                "System_FPR_%@2%": round(b2["system_end_to_end_ae"]["fpr"] * 100, 2),
                "Flagged_Unknown_AE_%@5%": round(
                    b5["holdout_flagged_unknown_ae_pct"] * 100, 2
                ),
                "Total_Alerted_%@5%": round(b5["cascade_ae_total_alert_pct"] * 100, 2),
            }
        )
    pd.DataFrame(zd_rows).to_csv(
        RESULTS_METRICS_DIR / "zero_day_summary.csv", index=False
    )
    logger.info("Saved cascade, target-recalibration & zero-day evaluation artifacts.")
    return full_report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate Additive Two-Stage Cascade & Zero-Day Suite.")
    parser.add_argument("--config", type=str, default="configs/final.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_cascade_and_zeroday_evaluation(cfg)


if __name__ == "__main__":
    main()
