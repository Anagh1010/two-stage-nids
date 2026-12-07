"""Leakage-free UNSW-NB15 ingestion, hygiene guards, and feature preprocessing."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.transformers import SignedLog1pTransformer

from src.config import (
    ALL_CLASSES,
    BINARY_TARGET,
    CATEGORICAL_COLS,
    CLASS_TO_IDX,
    DATA_PROCESSED_DIR,
    ID_COL,
    MODELS_DIR,
    MULTICLASS_TARGET,
    ensure_dirs,
    load_config,
    resolve_path,
    set_seed,
)

logger = logging.getLogger(__name__)


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip UTF-8 BOM and whitespace from column names."""
    df = df.copy()
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    return df


def load_raw_unsw(
    train_path: str | Path,
    test_path: str | Path,
    expected_train_rows: int = 175341,
    expected_test_rows: int = 82332,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official UNSW-NB15 splits with BOM fix, filename-swap guard, and id drop."""
    train_df = _clean_columns(pd.read_csv(train_path, encoding="utf-8-sig"))
    test_df = _clean_columns(pd.read_csv(test_path, encoding="utf-8-sig"))

    # Guardrail 1: Catch famous Kaggle train/test filename swap
    if len(train_df) == expected_test_rows and len(test_df) == expected_train_rows:
        logger.warning(
            "Detected swapped UNSW-NB15 train/test files (%d vs %d rows). Auto-swapping.",
            len(train_df),
            len(test_df),
        )
        train_df, test_df = test_df, train_df

    assert len(train_df) == expected_train_rows, (
        f"Expected {expected_train_rows} train rows, got {len(train_df)}"
    )
    assert len(test_df) == expected_test_rows, (
        f"Expected {expected_test_rows} test rows, got {len(test_df)}"
    )

    # Guardrail 2: Drop sequence identifier immediately
    cleaned = []
    for df in (train_df, test_df):
        if ID_COL in df.columns:
            df = df.drop(columns=[ID_COL])
        assert ID_COL not in df.columns, "id column was not removed!"
        df[MULTICLASS_TARGET] = df[MULTICLASS_TARGET].astype(str).str.strip()
        for col in CATEGORICAL_COLS:
            df[col] = df[col].astype(str).str.strip()
        unknown_cats = set(df[MULTICLASS_TARGET].unique()) - set(ALL_CLASSES)
        assert not unknown_cats, f"Unexpected attack_cat values: {unknown_cats}"
        cleaned.append(df)

    return cleaned[0], cleaned[1]


ENGINEERED_NUMERIC_COLS = [
    "byte_ratio",
    "pkt_ratio",
    "load_ratio",
    "ttl_diff",
    "loss_ratio",
    "bytes_per_pkt_src",
    "bytes_per_pkt_dst",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 7 purely per-flow cybersecurity ratio features (zero cross-row leakage)."""
    out = df.copy()
    sbytes = out["sbytes"].astype(np.float64)
    dbytes = out["dbytes"].astype(np.float64)
    spkts = out["spkts"].astype(np.float64)
    dpkts = out["dpkts"].astype(np.float64)
    sload = out["sload"].astype(np.float64)
    dload = out["dload"].astype(np.float64)
    sttl = out["sttl"].astype(np.float64)
    dttl = out["dttl"].astype(np.float64)
    sloss = out["sloss"].astype(np.float64)
    dloss = out["dloss"].astype(np.float64)

    out["byte_ratio"] = sbytes / (dbytes + 1.0)
    out["pkt_ratio"] = spkts / (dpkts + 1.0)
    out["load_ratio"] = sload / (dload + 1.0)
    out["ttl_diff"] = sttl - dttl
    out["loss_ratio"] = (sloss + dloss) / (spkts + dpkts + 1.0)
    out["bytes_per_pkt_src"] = sbytes / (spkts + 1.0)
    out["bytes_per_pkt_dst"] = dbytes / (dpkts + 1.0)
    return out


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) strictly excluding id and targets."""
    excluded = {ID_COL, BINARY_TARGET, MULTICLASS_TARGET}
    feature_cols = [c for c in df.columns if c not in excluded]
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    assert len(cat_cols) == 3, f"Expected 3 categorical cols, got {cat_cols}"
    assert len(num_cols) in (39, 39 + len(ENGINEERED_NUMERIC_COLS)), (
        f"Unexpected numeric col count: {len(num_cols)}"
    )
    return num_cols, cat_cols


def split_train_val(
    train_df: pd.DataFrame,
    val_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a stratified, duplicate-free Train/Validation split from the official training set.

    Groups exact duplicate feature vectors into the same fold using StratifiedGroupKFold
    so zero validation flows have an exact feature copy in the training fold.
    """
    n_splits = max(2, int(round(1.0 / val_size)))
    num_cols, cat_cols = get_feature_columns(train_df)
    groups = pd.util.hash_pandas_object(
        train_df[num_cols + cat_cols], index=False
    ).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        sgkf.split(train_df, train_df[MULTICLASS_TARGET], groups=groups)
    )
    assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0, (
        "Exact duplicate feature vectors leaked across Train and Validation folds!"
    )
    return (
        train_df.iloc[train_idx].reset_index(drop=True),
        train_df.iloc[val_idx].reset_index(drop=True),
    )


def extract_features_and_targets(
    df: pd.DataFrame,
    include_domain_features: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (X_features_only, y_binary, y_multiclass) with zero target leakage."""
    work_df = add_domain_features(df) if include_domain_features else df
    num_cols, cat_cols = get_feature_columns(work_df)
    X = work_df[num_cols + cat_cols].copy()
    y_bin = work_df[BINARY_TARGET].to_numpy(dtype=np.int64)
    y_multi = work_df[MULTICLASS_TARGET].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    assert BINARY_TARGET not in X.columns and MULTICLASS_TARGET not in X.columns
    assert ID_COL not in X.columns
    return X, y_bin, y_multi


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Create the leakage-free ColumnTransformer (signed-log + StandardScaler + OHE)."""
    num_pipeline = Pipeline(
        steps=[
            ("signed_log", SignedLog1pTransformer()),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32,
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_group_map(
    preprocessor: ColumnTransformer,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[list[str], dict[str, list[int]]]:
    """Map each transformed feature index back to its parent raw feature name.

    This allows aggregating OHE dummy contributions (TreeSHAP or MSE) back to
    the original 42 human-readable network flow features.
    """
    transformed_names = list(preprocessor.get_feature_names_out())
    group_map: dict[str, list[int]] = {}

    for idx, col in enumerate(numeric_cols):
        group_map[col] = [idx]

    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
    offset = len(numeric_cols)
    for cat_col, categories in zip(categorical_cols, ohe.categories_):
        n_cats = len(categories)
        group_map[cat_col] = list(range(offset, offset + n_cats))
        offset += n_cats

    assert offset == len(transformed_names), (
        f"Feature group offset mismatch: {offset} != {len(transformed_names)}"
    )
    return transformed_names, group_map


def prepare_and_save_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full preprocessing pipeline and persist fitted artifacts and splits."""
    ensure_dirs()
    seed = int(cfg["seed"])
    set_seed(seed)

    train_path = resolve_path(cfg["data"]["train_path"])
    test_path = resolve_path(cfg["data"]["test_path"])

    train_full_df, test_df = load_raw_unsw(
        train_path=train_path,
        test_path=test_path,
        expected_train_rows=int(cfg["data"]["expected_train_rows"]),
        expected_test_rows=int(cfg["data"]["expected_test_rows"]),
    )

    train_df, val_df = split_train_val(
        train_full_df,
        val_size=float(cfg["data"]["val_size"]),
        seed=seed,
    )

    X_train_raw, y_train_bin, y_train_multi = extract_features_and_targets(train_df)
    X_val_raw, y_val_bin, y_val_multi = extract_features_and_targets(val_df)
    X_test_raw, y_test_bin, y_test_multi = extract_features_and_targets(test_df)
    num_cols, cat_cols = get_feature_columns(X_train_raw)

    # Fit strictly on training fold only
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train = np.asarray(preprocessor.fit_transform(X_train_raw), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_raw), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float32)

    assert np.isfinite(X_train).all(), "Non-finite values in X_train"
    assert np.isfinite(X_val).all(), "Non-finite values in X_val"
    assert np.isfinite(X_test).all(), "Non-finite values in X_test"

    transformed_names, feature_group_map = build_feature_group_map(
        preprocessor, num_cols, cat_cols
    )

    # Compute benign baseline stats on raw numeric train features for XAI context
    benign_raw = X_train_raw.loc[y_train_bin == 0, num_cols]
    benign_numeric_stats = {
        col: {
            "mean": float(benign_raw[col].mean()),
            "median": float(benign_raw[col].median()),
            "p95": float(benign_raw[col].quantile(0.95)),
            "std": float(benign_raw[col].std()),
        }
        for col in num_cols
    }

    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    np.savez_compressed(
        DATA_PROCESSED_DIR / "splits.npz",
        X_train=X_train,
        y_train_bin=y_train_bin,
        y_train_multi=y_train_multi,
        X_val=X_val,
        y_val_bin=y_val_bin,
        y_val_multi=y_val_multi,
        X_test=X_test,
        y_test_bin=y_test_bin,
        y_test_multi=y_test_multi,
    )

    # Save raw test table with engineered per-flow ratios (plus ground truth for evaluation/demo)
    add_domain_features(test_df).to_parquet(
        DATA_PROCESSED_DIR / "test_raw.parquet", index=False
    )

    metadata = {
        "seed": seed,
        "train_shape": list(X_train.shape),
        "val_shape": list(X_val.shape),
        "test_shape": list(X_test.shape),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "raw_feature_cols": num_cols + cat_cols,
        "transformed_feature_names": transformed_names,
        "feature_group_map": feature_group_map,
        "classes": ALL_CLASSES,
        "benign_numeric_stats": benign_numeric_stats,
    }
    with open(DATA_PROCESSED_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def load_processed_splits() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load cached preprocessed splits and metadata."""
    npz = np.load(DATA_PROCESSED_DIR / "splits.npz")
    splits = {k: npz[k] for k in npz.files}
    with open(DATA_PROCESSED_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return splits, metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run UNSW-NB15 preprocessing pipeline.")
    parser.add_argument("--config", type=str, default="configs/final.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    meta = prepare_and_save_splits(cfg)
    print(
        f"Preprocessing complete: train={meta['train_shape']}, "
        f"val={meta['val_shape']}, test={meta['test_shape']}, "
        f"features={len(meta['transformed_feature_names'])}"
    )


if __name__ == "__main__":
    main()
