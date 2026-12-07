"""Reusable Two-Stage Cascaded Hybrid NIDS inference & additive routing engine."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.config import ALL_CLASSES, NORMAL_CLASS, get_severity


class TwoStageCascade:
    """Chains a supervised Stage 1 classifier with an unsupervised Stage 2 anomaly detector.

    Additive routing rule (Stage 2 can only ADD alerts, never cancel Stage 1 alerts):
      1. Stage 1 computes class probabilities P(c | x) with Normal at index 0.
         Let P(Attack) = 1 - P(Normal) and p_best_attack = max_{c >= 1} P(c | x).
      2. If P(Attack) >= tau_s1:
           -> Always alert (exits Stage 1 immediately):
              - If p_best_attack >= tau_conf: KNOWN_ATTACK (<family>)
              - Else: SUSPECTED_ATTACK (low-confidence attack family)
      3. Else (P(Attack) < tau_s1 — Stage 1 cleared flow as Benign):
           -> Route flow to Stage 2 anomaly detector:
              - If score > tau_s2: UNKNOWN_ANOMALY (Potential Zero-Day)
              - Else: BENIGN
    """

    def __init__(
        self,
        stage1_predict_proba: Callable[[np.ndarray], np.ndarray],
        stage2_score_fn: Callable[[np.ndarray], np.ndarray],
        classes: list[str] = ALL_CLASSES,
        tau_s1: float = 0.50,
        tau_conf: float = 0.65,
        tau_s2: float = 0.50,
    ) -> None:
        assert classes[0] == NORMAL_CLASS, "Normal must be class index 0"
        self.stage1_predict_proba = stage1_predict_proba
        self.stage2_score_fn = stage2_score_fn
        self.classes = list(classes)
        self.tau_s1 = float(tau_s1)
        self.tau_conf = float(tau_conf)
        self.tau_s2 = float(tau_s2)

    def predict_batch(
        self,
        X: np.ndarray,
        compute_all_stage2: bool = False,
    ) -> dict[str, Any]:
        """Run additive cascaded inference over a batch of preprocessed feature vectors."""
        X_arr = np.asarray(X, dtype=np.float32)
        n = len(X_arr)

        probs = np.asarray(self.stage1_predict_proba(X_arr), dtype=np.float32)
        p_normal = probs[:, 0]
        p_attack = 1.0 - p_normal

        attack_probs = probs[:, 1:]
        best_atk_rel = np.argmax(attack_probs, axis=1)
        best_atk_idx = best_atk_rel + 1
        best_atk_prob = attack_probs[np.arange(n), best_atk_rel]

        stage1_alert = p_attack >= self.tau_s1
        known_attack = stage1_alert & (best_atk_prob >= self.tau_conf)
        low_conf_s1 = stage1_alert & (~known_attack)
        s1_benign = ~stage1_alert
        # Stage 2 inspects both Stage-1-benign flows (additive catch) and
        # low-confidence Stage 1 alerts (relabeling uncertain high-MSE flows).
        routed_to_stage2 = ~known_attack

        stage2_scores = np.zeros(n, dtype=np.float32)
        if compute_all_stage2:
            stage2_scores = np.asarray(self.stage2_score_fn(X_arr), dtype=np.float32)
        elif np.any(routed_to_stage2):
            stage2_scores[routed_to_stage2] = np.asarray(
                self.stage2_score_fn(X_arr[routed_to_stage2]), dtype=np.float32
            )

        s2_high_mse = stage2_scores > self.tau_s2
        stage2_relabelled = low_conf_s1 & s2_high_mse
        stage2_benign_catch = s1_benign & s2_high_mse
        stage2_triggered = stage2_relabelled | stage2_benign_catch
        suspected_attack = low_conf_s1 & (~s2_high_mse)

        statuses = np.full(n, "BENIGN", dtype=object)
        statuses[known_attack] = "KNOWN_ATTACK"
        statuses[suspected_attack] = "SUSPECTED_ATTACK"
        statuses[stage2_triggered] = "UNKNOWN_ANOMALY"

        labels = np.full(n, NORMAL_CLASS, dtype=object)
        for i in np.where(known_attack)[0]:
            labels[i] = self.classes[int(best_atk_idx[i])]
        for i in np.where(suspected_attack)[0]:
            labels[i] = f"Suspected ({self.classes[int(best_atk_idx[i])]})"
        labels[stage2_triggered] = "Unknown Anomaly"

        severities = np.full(n, "Low", dtype=object)
        for i in np.where(known_attack)[0]:
            severities[i] = get_severity(labels[i])
        for i in np.where(suspected_attack)[0]:
            severities[i] = "High" if float(p_attack[i]) >= 0.90 else "Medium"
        for i in np.where(stage2_triggered)[0]:
            ratio = float(stage2_scores[i] / max(self.tau_s2, 1e-8))
            severities[i] = get_severity("Unknown Anomaly", anomaly_ratio=ratio)

        return {
            "stage1_probs": probs,
            "p_attack": p_attack,
            "best_attack_idx": best_atk_idx,
            "best_attack_prob": best_atk_prob,
            "stage1_triggered": stage1_alert,
            "known_attack": known_attack,
            "suspected_attack": suspected_attack,
            "routed_to_stage2": routed_to_stage2,
            "stage2_scores": stage2_scores,
            "stage2_triggered": stage2_triggered,
            "final_status": statuses,
            "final_label": labels,
            "final_is_attack": statuses != "BENIGN",
            "severity": severities,
        }

    def predict_single(self, x_row: np.ndarray) -> dict[str, Any]:
        """Run cascaded inference on a single preprocessed flow vector (1D or (1, D))."""
        arr = np.asarray(x_row, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        out = self.predict_batch(arr, compute_all_stage2=False)
        return {
            "status": str(out["final_status"][0]),
            "label": str(out["final_label"][0]),
            "severity": str(out["severity"][0]),
            "is_attack": bool(out["final_is_attack"][0]),
            "p_attack": float(out["p_attack"][0]),
            "best_attack_family": self.classes[int(out["best_attack_idx"][0])],
            "best_attack_prob": float(out["best_attack_prob"][0]),
            "routed_to_stage2": bool(out["routed_to_stage2"][0]),
            "stage2_score": float(out["stage2_scores"][0]),
            "stage1_probs": {
                cls: float(out["stage1_probs"][0, i])
                for i, cls in enumerate(self.classes)
            },
        }


def apply_cascade_thresholds(
    p_attack: np.ndarray,
    best_attack_idx: np.ndarray,
    best_attack_prob: np.ndarray,
    stage2_scores: np.ndarray,
    classes: list[str],
    tau_s1: float,
    tau_conf: float,
    tau_s2: float,
) -> dict[str, np.ndarray]:
    """Fast vectorized additive cascade re-thresholding for interactive SOC dashboard sliders."""
    n = len(p_attack)
    stage1_alert = p_attack >= tau_s1
    known_attack = stage1_alert & (best_attack_prob >= tau_conf)
    low_conf_s1 = stage1_alert & (~known_attack)
    s1_benign = ~stage1_alert
    routed = ~known_attack
    s2_high = stage2_scores > tau_s2
    stage2_trig = routed & s2_high
    suspected_attack = low_conf_s1 & (~s2_high)

    statuses = np.full(n, "BENIGN", dtype=object)
    statuses[known_attack] = "KNOWN_ATTACK"
    statuses[suspected_attack] = "SUSPECTED_ATTACK"
    statuses[stage2_trig] = "UNKNOWN_ANOMALY"

    labels = np.full(n, NORMAL_CLASS, dtype=object)
    cls_arr = np.asarray(classes, dtype=object)
    labels[known_attack] = cls_arr[best_attack_idx[known_attack]]
    for i in np.where(suspected_attack)[0]:
        labels[i] = f"Suspected ({cls_arr[best_attack_idx[i]]})"
    labels[stage2_trig] = "Unknown Anomaly"

    return {
        "stage1_triggered": stage1_alert,
        "known_attack": known_attack,
        "suspected_attack": suspected_attack,
        "routed_to_stage2": routed,
        "stage2_triggered": stage2_trig,
        "final_status": statuses,
        "final_label": labels,
        "final_is_attack": statuses != "BENIGN",
    }
