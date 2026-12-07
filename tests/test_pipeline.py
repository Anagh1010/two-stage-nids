"""Unit tests for UNSW-NB15 data hygiene, leakage guards, and preprocessing."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    ALL_CLASSES,
    BINARY_TARGET,
    CATEGORICAL_COLS,
    ID_COL,
    MODELS_DIR,
    MULTICLASS_TARGET,
    load_config,
    resolve_path,
)
from src.preprocessing import (
    SignedLog1pTransformer,
    build_feature_group_map,
    build_preprocessor,
    extract_features_and_targets,
    get_feature_columns,
    load_processed_splits,
    load_raw_unsw,
    split_train_val,
)


def test_bom_clean_and_exact_row_counts():
    cfg = load_config("configs/final.yaml")
    train_df, test_df = load_raw_unsw(
        resolve_path(cfg["data"]["train_path"]),
        resolve_path(cfg["data"]["test_path"]),
    )
    assert len(train_df) == 175341
    assert len(test_df) == 82332
    assert ID_COL not in train_df.columns
    assert ID_COL not in test_df.columns
    assert not any(c.startswith("\ufeff") for c in train_df.columns)


def test_filename_swap_guard_auto_recovers():
    cfg = load_config("configs/final.yaml")
    # Deliberately pass test_path as train_path and vice versa
    train_df, test_df = load_raw_unsw(
        train_path=resolve_path(cfg["data"]["test_path"]),
        test_path=resolve_path(cfg["data"]["train_path"]),
    )
    assert len(train_df) == 175341
    assert len(test_df) == 82332


def test_no_target_or_id_leakage():
    cfg = load_config("configs/final.yaml")
    train_df, _ = load_raw_unsw(
        resolve_path(cfg["data"]["train_path"]),
        resolve_path(cfg["data"]["test_path"]),
    )
    X, y_bin, y_multi = extract_features_and_targets(train_df.head(500))
    assert X.shape[1] == 49
    assert ID_COL not in X.columns
    assert BINARY_TARGET not in X.columns
    assert MULTICLASS_TARGET not in X.columns
    assert set(np.unique(y_bin)).issubset({0, 1})
    assert set(np.unique(y_multi)).issubset(set(range(len(ALL_CLASSES))))


def test_signed_log1p_handles_negatives_and_extremes():
    tf = SignedLog1pTransformer()
    arr = np.array([[-100.0, 0.0, 1e9, np.nan, np.inf, -np.inf]], dtype=np.float64)
    out = tf.transform(arr)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out[0, 0] < 0
    assert out[0, 1] == 0.0
    assert out[0, 2] > 0


def test_ohe_ignores_unseen_test_categories():
    num_cols = [f"f{i}" for i in range(39)]
    train_toy = pd.DataFrame(
        {**{c: [0.0, 10.0, 100.0] for c in num_cols}, "proto": ["tcp", "udp", "arp"], "service": ["-", "http", "dns"], "state": ["FIN", "INT", "CON"]}
    )
    test_toy = pd.DataFrame(
        {**{c: [5.0] for c in num_cols}, "proto": ["unseen_proto"], "service": ["unseen_svc"], "state": ["ACC"]}
    )
    pre = build_preprocessor(num_cols, CATEGORICAL_COLS)
    X_tr = pre.fit_transform(train_toy)
    X_te = pre.transform(test_toy)
    assert X_te.shape[1] == X_tr.shape[1]
    assert np.isfinite(X_te).all()
    # Categorical block for unseen categories must be all zeros
    assert np.allclose(X_te[0, 39:], 0.0)
    _, group_map = build_feature_group_map(pre, num_cols, CATEGORICAL_COLS)
    assert len(group_map) == 42


def test_saved_processed_splits_and_preprocessor():
    pre_path = MODELS_DIR / "preprocessor.joblib"
    if not pre_path.exists():
        pytest.skip("Preprocessed artifacts not yet generated.")
    pre = joblib.load(pre_path)
    splits, meta = load_processed_splits()
    assert splits["X_train"].dtype == np.float32
    assert splits["X_val"].dtype == np.float32
    assert splits["X_test"].dtype == np.float32
    assert splits["X_train"].shape[0] + splits["X_val"].shape[0] == 175341
    assert splits["X_test"].shape[0] == 82332
    assert np.isfinite(splits["X_train"]).all()
    assert np.isfinite(splits["X_val"]).all()
    assert np.isfinite(splits["X_test"]).all()
    assert len(meta["feature_group_map"]) == 49
    assert hasattr(pre, "transform")


def test_zero_duplicate_leakage_between_train_and_val():
    cfg = load_config("configs/final.yaml")
    train_df, _ = load_raw_unsw(
        resolve_path(cfg["data"]["train_path"]),
        resolve_path(cfg["data"]["test_path"]),
    )
    tr_fold, val_fold = split_train_val(train_df, val_size=0.20, seed=42)
    num_cols, cat_cols = get_feature_columns(tr_fold)
    feat_cols = num_cols + cat_cols
    tr_hashes = set(pd.util.hash_pandas_object(tr_fold[feat_cols], index=False))
    val_hashes = set(pd.util.hash_pandas_object(val_fold[feat_cols], index=False))
    assert len(tr_hashes & val_hashes) == 0, "Exact duplicate rows leaked between train and val!"
