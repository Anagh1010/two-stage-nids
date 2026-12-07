"""Unit & integration tests for cascade inference schema, latency, and XAI outputs."""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
import pytest

from src.cascade import TwoStageCascade
from src.config import ALL_CLASSES, DATA_PROCESSED_DIR, MODELS_DIR
from src.explain import HybridNIDSExplainer
from src.models_torch import compute_reconstruction_errors, load_autoencoder_checkpoint
from src.preprocessing import load_processed_splits
import torch


def _load_artifacts_or_skip():
    xgb_path = MODELS_DIR / "xgboost_stage1.joblib"
    ae_path = MODELS_DIR / "autoencoder_stage2.pt"
    pre_path = MODELS_DIR / "preprocessor.joblib"
    if not (xgb_path.exists() and ae_path.exists() and pre_path.exists()):
        pytest.skip("Trained Stage 1 / Stage 2 artifacts not yet generated.")

    xgb_bundle = joblib.load(xgb_path)
    ae_model, ae_meta = load_autoencoder_checkpoint(ae_path, device=torch.device("cpu"))
    pre = joblib.load(pre_path)
    splits, meta = load_processed_splits()
    return xgb_bundle, ae_model, ae_meta, pre, splits, meta


def test_single_flow_cascade_schema_and_determinism():
    xgb_bundle, ae_model, ae_meta, _, splits, _ = _load_artifacts_or_skip()
    tau_s1 = float(xgb_bundle["derived_thresholds"]["fpr_2pct"]["threshold"])
    tau_s2 = float(ae_meta["thresholds"]["fpr_2pct"])

    cascade = TwoStageCascade(
        stage1_predict_proba=xgb_bundle["multiclass"].predict_proba,
        stage2_score_fn=lambda x: compute_reconstruction_errors(
            ae_model, x, device=torch.device("cpu")
        ),
        classes=ALL_CLASSES,
        tau_s1=tau_s1,
        tau_conf=0.65,
        tau_s2=tau_s2,
    )

    x_sample = splits["X_test"][0]
    out1 = cascade.predict_single(x_sample)
    out2 = cascade.predict_single(x_sample)

    assert out1["status"] in {"BENIGN", "KNOWN_ATTACK", "SUSPECTED_ATTACK", "UNKNOWN_ANOMALY"}
    assert out1["severity"] in {"Low", "Medium", "High"}
    assert 0.0 <= out1["p_attack"] <= 1.0
    assert len(out1["stage1_probs"]) == len(ALL_CLASSES)
    assert np.isclose(sum(out1["stage1_probs"].values()), 1.0, atol=1e-4)
    # Deterministic across repeated calls
    assert out1["status"] == out2["status"]
    assert np.isclose(out1["p_attack"], out2["p_attack"], atol=1e-6)
    assert np.isclose(out1["stage2_score"], out2["stage2_score"], atol=1e-6)


def test_single_flow_inference_under_50ms():
    xgb_bundle, ae_model, ae_meta, _, splits, _ = _load_artifacts_or_skip()
    tau_s1 = float(xgb_bundle["derived_thresholds"]["fpr_2pct"]["threshold"])
    tau_s2 = float(ae_meta["thresholds"]["fpr_2pct"])

    cascade = TwoStageCascade(
        stage1_predict_proba=xgb_bundle["multiclass"].predict_proba,
        stage2_score_fn=lambda x: compute_reconstruction_errors(
            ae_model, x, device=torch.device("cpu")
        ),
        classes=ALL_CLASSES,
        tau_s1=tau_s1,
        tau_conf=0.65,
        tau_s2=tau_s2,
    )

    # Warmup
    _ = cascade.predict_single(splits["X_test"][0])

    latencies_ms = []
    for i in range(60):
        t0 = time.perf_counter()
        _ = cascade.predict_single(splits["X_test"][i])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    assert median_ms < 50.0, f"Median single-flow latency too high: {median_ms:.2f}ms"


def test_xai_stage1_and_stage2_drivers():
    xgb_bundle, ae_model, _, _, splits, meta = _load_artifacts_or_skip()
    test_raw = pd.read_parquet(DATA_PROCESSED_DIR / "test_raw.parquet")

    explainer = HybridNIDSExplainer(
        xgb_model=xgb_bundle["multiclass"],
        ae_model=ae_model,
        feature_group_map=meta["feature_group_map"],
        benign_numeric_stats=meta["benign_numeric_stats"],
        device=torch.device("cpu"),
    )

    # Find an attack flow from official test set
    atk_idx = int(np.where(splits["y_test_bin"] == 1)[0][0])
    x_row = splits["X_test"][atk_idx]
    raw_row = test_raw.iloc[atk_idx].to_dict()

    s1_drivers = explainer.explain_stage1_single(
        x_row, target_class_idx=int(splits["y_test_multi"][atk_idx]), raw_row=raw_row
    )
    assert len(s1_drivers) == 3
    for d in s1_drivers:
        assert d["feature"] in meta["raw_feature_cols"]
        assert isinstance(d["shap_value"], float)
        assert len(d["description"]) > 0

    mse, s2_drivers = explainer.explain_stage2_single(x_row, raw_row=raw_row)
    assert mse >= 0.0
    assert len(s2_drivers) == 3
    for d in s2_drivers:
        assert d["feature"] in meta["raw_feature_cols"]
        assert d["mse_contribution"] >= 0.0
        assert 0.0 <= d["share_pct"] <= 100.0


def test_additive_cascade_monotonicity():
    """Verify Stage 2 only adds alerts and never cancels a Stage 1 alert."""
    xgb_bundle, ae_model, ae_meta, _, splits, _ = _load_artifacts_or_skip()
    tau_s1 = float(xgb_bundle["derived_thresholds"]["fpr_2pct"]["threshold"])
    tau_s2 = float(ae_meta["thresholds"]["fpr_2pct"])

    cascade = TwoStageCascade(
        stage1_predict_proba=xgb_bundle["multiclass"].predict_proba,
        stage2_score_fn=lambda x: compute_reconstruction_errors(
            ae_model, x, device=torch.device("cpu")
        ),
        classes=ALL_CLASSES,
        tau_s1=tau_s1,
        tau_conf=0.65,
        tau_s2=tau_s2,
    )
    out = cascade.predict_batch(splits["X_test"][:500])
    # Every flow triggered by Stage 1 must remain an alert in the final cascade
    assert np.all(out["final_is_attack"][out["stage1_triggered"]])
    # High-confidence known attacks exit at Stage 1; all other flows are reviewed by Stage 2
    assert np.array_equal(out["routed_to_stage2"], ~out["known_attack"])
