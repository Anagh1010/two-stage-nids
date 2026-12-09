"""Phase 3: Train and benchmark Stage 1 supervised models (Binary & 10-Class) + SMOTE ablation."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

from src.config import (
    ALL_CLASSES,
    MODELS_DIR,
    RESULTS_METRICS_DIR,
    ensure_dirs,
    get_torch_device,
    load_config,
    set_seed,
)
from src.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    measure_inference_latency,
    tune_threshold_for_fpr,
)
from src.models_torch import (
    predict_mlp_proba,
    save_torch_checkpoint,
    train_deep_mlp,
)
from src.preprocessing import load_processed_splits

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _compute_balanced_weights(
    y: np.ndarray,
    n_classes: int,
    power: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tempered (square-root) balanced class & sample weights for better calibration.

    Using w_c^0.5 (clipped to [0.5, 8.0]) boosts rare attack families (Worms, Shellcode,
    Backdoor) without inflating false positives on Normal traffic under distribution shift.
    """
    classes = np.arange(n_classes)
    raw_w = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    cls_w = np.power(raw_w, power)
    cls_w = np.clip(cls_w, 0.5, 8.0).astype(np.float32)
    sample_w = cls_w[y].astype(np.float32)
    return cls_w, sample_w


def _tune_xgboost_multiclass(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Tune XGBoost multiclass hyperparameters on validation Macro-F1 via Optuna."""
    # Subsample slightly during Optuna trials only if needed? Full 140k with hist is very fast (~3s/trial)
    def objective(trial: optuna.Trial) -> float:
        t_trial = time.perf_counter()
        params = {
            "n_estimators": 220,
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.18, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "objective": "multi:softprob",
            "num_class": len(ALL_CLASSES),
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "early_stopping_rounds": 15,
            "random_state": seed,
            "n_jobs": -1,
        }
        clf = XGBClassifier(**params)
        clf.fit(
            X_train,
            y_train,
            sample_weight=sample_w_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        preds = np.argmax(clf.predict_proba(X_val), axis=1)
        score = float(f1_score(y_val, preds, average="macro", zero_division=0))  # type: ignore[arg-type]
        logger.info(
            "  Optuna trial %d/%d | val Macro-F1=%.4f | depth=%d | lr=%.3f (%.1fs)",
            trial.number + 1,
            n_trials,
            score,
            params["max_depth"],
            params["learning_rate"],
            time.perf_counter() - t_trial,
        )
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info(
        "Optuna XGBoost best val Macro-F1=%.4f params=%s",
        study.best_value,
        study.best_params,
    )
    return dict(study.best_params)


def _eval_binary_all_operating_points(
    y_val_bin: np.ndarray,
    val_prob: np.ndarray,
    y_test_bin: np.ndarray,
    test_prob: np.ndarray,
    fpr_budgets: list[float],
) -> dict[str, Any]:
    """Evaluate a binary detector at default 0.50 and validation-tuned FPR budgets."""
    res: dict[str, Any] = {
        "val_default_0.50": compute_binary_metrics(y_val_bin, val_prob, threshold=0.50),
        "test_default_0.50": compute_binary_metrics(y_test_bin, test_prob, threshold=0.50),
        "tuned_operating_points": {},
    }
    for budget in fpr_budgets:
        key = f"fpr_{int(round(budget * 100))}pct"
        tuned = tune_threshold_for_fpr(y_val_bin, val_prob, max_fpr=budget)
        thr = tuned["threshold"]
        res["tuned_operating_points"][key] = {
            "tuning_info": tuned,
            "val": compute_binary_metrics(y_val_bin, val_prob, threshold=thr),
            "test": compute_binary_metrics(y_test_bin, test_prob, threshold=thr),
        }
    return res


def run_stage1_training(cfg: dict[str, Any], resume: bool = False) -> dict[str, Any]:
    """Train all Stage 1 models (binary + 10-class), run SMOTE ablation, and save benchmarks."""
    ensure_dirs()
    seed = int(cfg["seed"])
    set_seed(seed)
    device = get_torch_device()
    logger.info("Stage 1 training using PyTorch device: %s (resume=%s)", device, resume)

    splits, metadata = load_processed_splits()
    X_train = splits["X_train"]
    y_train_bin = splits["y_train_bin"]
    y_train_multi = splits["y_train_multi"]
    X_val = splits["X_val"]
    y_val_bin = splits["y_val_bin"]
    y_val_multi = splits["y_val_multi"]
    X_test = splits["X_test"]
    y_test_bin = splits["y_test_bin"]
    y_test_multi = splits["y_test_multi"]

    fpr_budgets = [float(b) for b in cfg["cascade"]["fpr_budgets"]]
    n_classes = len(ALL_CLASSES)
    cls_w_multi, sample_w_multi = _compute_balanced_weights(y_train_multi, n_classes)
    cls_w_bin, _ = _compute_balanced_weights(y_train_bin, 2)
    scale_pos_weight = float((y_train_bin == 0).sum() / max((y_train_bin == 1).sum(), 1))

    benchmarks: dict[str, Any] = {
        "binary": {},
        "multiclass": {},
        "latency_ms": {},
        "xgboost_best_params": {},
        "xgboost_derived_binary_thresholds": {},
    }

    # ------------------------------------------------------------------
    # 1 & 2. Logistic Regression & Random Forest (Baselines)
    # ------------------------------------------------------------------
    baselines_path = MODELS_DIR / "baselines_stage1.joblib"
    if resume and baselines_path.exists():
        logger.info("[1-2/5] Resuming saved Logistic Regression & Random Forest from %s", baselines_path)
        b_bundle = joblib.load(baselines_path)
        lr_bin, lr_multi = b_bundle["lr_binary"], b_bundle["lr_multiclass"]
        rf_bin, rf_multi = b_bundle["rf_binary"], b_bundle["rf_multiclass"]
        lr_sec, rf_sec = 0.0, 0.0
    else:
        logger.info("[1/5] Training Logistic Regression (binary & multiclass)...")
        t0 = time.perf_counter()
        lr_bin = LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", random_state=seed
        )
        lr_bin.fit(X_train, y_train_bin)
        lr_multi = LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", random_state=seed
        )
        lr_multi.fit(X_train, y_train_multi)
        lr_sec = round(time.perf_counter() - t0, 2)

        logger.info("[2/5] Training Random Forest (binary & multiclass)...")
        t0 = time.perf_counter()
        rf_n = int(cfg["stage1"]["rf_n_estimators"])
        rf_depth = int(cfg["stage1"]["rf_max_depth"])
        rf_bin = RandomForestClassifier(
            n_estimators=rf_n,
            max_depth=rf_depth,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        rf_bin.fit(X_train, y_train_bin)
        rf_multi = RandomForestClassifier(
            n_estimators=rf_n,
            max_depth=rf_depth,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        rf_multi.fit(X_train, y_train_multi)
        rf_sec = round(time.perf_counter() - t0, 2)
        joblib.dump(
            {
                "lr_binary": lr_bin,
                "lr_multiclass": lr_multi,
                "rf_binary": rf_bin,
                "rf_multiclass": rf_multi,
            },
            baselines_path,
            compress=3,
        )

    benchmarks["binary"]["LogisticRegression"] = _eval_binary_all_operating_points(
        y_val_bin, lr_bin.predict_proba(X_val)[:, 1], y_test_bin, lr_bin.predict_proba(X_test)[:, 1], fpr_budgets
    )
    benchmarks["multiclass"]["LogisticRegression"] = {
        "val": compute_multiclass_metrics(y_val_multi, lr_multi.predict_proba(X_val)),
        "test": compute_multiclass_metrics(y_test_multi, lr_multi.predict_proba(X_test)),
        "train_seconds": lr_sec,
    }
    benchmarks["latency_ms"]["LogisticRegression"] = measure_inference_latency(
        lr_multi.predict_proba, X_test
    )
    logger.info(
        "LR done | Val Macro-F1=%.4f | Test Macro-F1=%.4f",
        benchmarks["multiclass"]["LogisticRegression"]["val"]["macro_f1"],
        benchmarks["multiclass"]["LogisticRegression"]["test"]["macro_f1"],
    )

    benchmarks["binary"]["RandomForest"] = _eval_binary_all_operating_points(
        y_val_bin, rf_bin.predict_proba(X_val)[:, 1], y_test_bin, rf_bin.predict_proba(X_test)[:, 1], fpr_budgets
    )
    benchmarks["multiclass"]["RandomForest"] = {
        "val": compute_multiclass_metrics(y_val_multi, rf_multi.predict_proba(X_val)),
        "test": compute_multiclass_metrics(y_test_multi, rf_multi.predict_proba(X_test)),
        "train_seconds": rf_sec,
    }
    benchmarks["latency_ms"]["RandomForest"] = measure_inference_latency(
        rf_multi.predict_proba, X_test
    )
    logger.info(
        "RF done | Val Macro-F1=%.4f | Test Macro-F1=%.4f",
        benchmarks["multiclass"]["RandomForest"]["val"]["macro_f1"],
        benchmarks["multiclass"]["RandomForest"]["test"]["macro_f1"],
    )
    del lr_bin, lr_multi, rf_bin, rf_multi
    gc.collect()

    # ------------------------------------------------------------------
    # 3. XGBoost (Primary Production Model — Optuna Tuned)
    # ------------------------------------------------------------------
    xgb_path = MODELS_DIR / "xgboost_stage1.joblib"
    if resume and xgb_path.exists():
        logger.info("[3/5] Resuming saved Optuna-tuned XGBoost from %s", xgb_path)
        x_bundle = joblib.load(xgb_path)
        xgb_bin, xgb_multi = x_bundle["binary"], x_bundle["multiclass"]
        best_xgb_params = x_bundle["best_params"]
        xgb_sec = 0.0
    else:
        logger.info("[3/5] Tuning & training XGBoost (primary Stage 1 engine)...")
        t0 = time.perf_counter()
        best_xgb_params = _tune_xgboost_multiclass(
            X_train,
            y_train_multi,
            sample_w_multi,
            X_val,
            y_val_multi,
            n_trials=int(cfg["stage1"]["optuna_trials"]),
            seed=seed,
        )
        xgb_bin = XGBClassifier(
            **best_xgb_params,
            n_estimators=600,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=seed,
            n_jobs=-1,
        )
        xgb_bin.fit(X_train, y_train_bin, eval_set=[(X_val, y_val_bin)], verbose=False)

        xgb_multi = XGBClassifier(
            **best_xgb_params,
            n_estimators=600,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=seed,
            n_jobs=-1,
        )
        xgb_multi.fit(
            X_train,
            y_train_multi,
            sample_weight=sample_w_multi,
            eval_set=[(X_val, y_val_multi)],
            verbose=False,
        )
        xgb_sec = round(time.perf_counter() - t0, 2)

    benchmarks["xgboost_best_params"] = best_xgb_params
    benchmarks["binary"]["XGBoost"] = _eval_binary_all_operating_points(
        y_val_bin,
        xgb_bin.predict_proba(X_val)[:, 1],
        y_test_bin,
        xgb_bin.predict_proba(X_test)[:, 1],
        fpr_budgets,
    )
    xgb_val_probs = xgb_multi.predict_proba(X_val)
    xgb_test_probs = xgb_multi.predict_proba(X_test)
    benchmarks["multiclass"]["XGBoost"] = {
        "val": compute_multiclass_metrics(y_val_multi, xgb_val_probs),
        "test": compute_multiclass_metrics(y_test_multi, xgb_test_probs),
        "train_seconds": xgb_sec,
    }
    benchmarks["latency_ms"]["XGBoost"] = measure_inference_latency(
        xgb_multi.predict_proba, X_test
    )

    # Tune Stage 1 cascade binary thresholds from multiclass P(Attack) = 1 - P(Normal)
    xgb_derived_val_p = 1.0 - xgb_val_probs[:, 0]
    xgb_derived_test_p = 1.0 - xgb_test_probs[:, 0]
    derived_bin_eval = _eval_binary_all_operating_points(
        y_val_bin, xgb_derived_val_p, y_test_bin, xgb_derived_test_p, fpr_budgets
    )
    benchmarks["xgboost_derived_binary_thresholds"] = derived_bin_eval

    if not (resume and xgb_path.exists()):
        joblib.dump(
            {
                "binary": xgb_bin,
                "multiclass": xgb_multi,
                "best_params": best_xgb_params,
                "derived_thresholds": {
                    k: v["tuning_info"]
                    for k, v in derived_bin_eval["tuned_operating_points"].items()
                },
                "classes": ALL_CLASSES,
            },
            xgb_path,
            compress=3,
        )
    logger.info(
        "XGBoost done | Val Macro-F1=%.4f | Test Macro-F1=%.4f | Median single latency=%.2fms",
        benchmarks["multiclass"]["XGBoost"]["val"]["macro_f1"],
        benchmarks["multiclass"]["XGBoost"]["test"]["macro_f1"],
        benchmarks["latency_ms"]["XGBoost"]["single_flow_median_ms"],
    )

    # ------------------------------------------------------------------
    # 4. LightGBM (Benchmark)
    # ------------------------------------------------------------------
    lgb_path = MODELS_DIR / "lightgbm_stage1.joblib"
    if resume and lgb_path.exists():
        logger.info("[4/5] Resuming saved LightGBM from %s", lgb_path)
        l_bundle = joblib.load(lgb_path)
        lgb_bin, lgb_multi = l_bundle["binary"], l_bundle["multiclass"]
        lgb_sec = 0.0
    else:
        logger.info("[4/5] Training LightGBM (binary & multiclass)...")
        t0 = time.perf_counter()
        lgb_bin = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb_bin.fit(
            X_train,
            y_train_bin,
            eval_set=[(X_val, y_val_bin)],
            callbacks=[lgb_early_stopping(30, verbose=False)],
        )
        lgb_multi = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=n_classes,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb_multi.fit(
            X_train,
            y_train_multi,
            sample_weight=sample_w_multi,
            eval_set=[(X_val, y_val_multi)],
            callbacks=[lgb_early_stopping(30, verbose=False)],
        )
        lgb_sec = round(time.perf_counter() - t0, 2)
        joblib.dump(
            {"binary": lgb_bin, "multiclass": lgb_multi, "classes": ALL_CLASSES},
            lgb_path,
            compress=3,
        )

    benchmarks["binary"]["LightGBM"] = _eval_binary_all_operating_points(
        y_val_bin,
        lgb_bin.predict_proba(X_val)[:, 1],
        y_test_bin,
        lgb_bin.predict_proba(X_test)[:, 1],
        fpr_budgets,
    )
    benchmarks["multiclass"]["LightGBM"] = {
        "val": compute_multiclass_metrics(y_val_multi, lgb_multi.predict_proba(X_val)),
        "test": compute_multiclass_metrics(y_test_multi, lgb_multi.predict_proba(X_test)),
        "train_seconds": lgb_sec,
    }
    benchmarks["latency_ms"]["LightGBM"] = measure_inference_latency(
        lgb_multi.predict_proba, X_test
    )
    logger.info(
        "LightGBM done | Val Macro-F1=%.4f | Test Macro-F1=%.4f",
        benchmarks["multiclass"]["LightGBM"]["val"]["macro_f1"],
        benchmarks["multiclass"]["LightGBM"]["test"]["macro_f1"],
    )
    del lgb_bin, lgb_multi
    gc.collect()

    # ------------------------------------------------------------------
    # 5. PyTorch Deep MLP (Deep Tabular Benchmark)
    # ------------------------------------------------------------------
    logger.info("[5/5] Training PyTorch DeepMLP (binary & multiclass)...")
    t0 = time.perf_counter()
    mlp_epochs = int(cfg["stage1"]["mlp_epochs"])
    mlp_bs = int(cfg["stage1"]["mlp_batch_size"])
    mlp_lr = float(cfg["stage1"]["mlp_lr"])
    mlp_pat = int(cfg["stage1"]["mlp_patience"])

    mlp_bin, mlp_bin_hist = train_deep_mlp(
        X_train,
        y_train_bin,
        X_val,
        y_val_bin,
        num_classes=2,
        class_weights=cls_w_bin,
        epochs=mlp_epochs,
        batch_size=mlp_bs,
        lr=mlp_lr,
        patience=mlp_pat,
        device=device,
    )
    benchmarks["binary"]["DeepMLP"] = _eval_binary_all_operating_points(
        y_val_bin,
        predict_mlp_proba(mlp_bin, X_val, device=device),
        y_test_bin,
        predict_mlp_proba(mlp_bin, X_test, device=device),
        fpr_budgets,
    )
    save_torch_checkpoint(
        MODELS_DIR / "mlp_stage1_binary.pt",
        mlp_bin,
        {
            "input_dim": int(X_train.shape[1]),
            "output_dim": 1,
            "hidden_dims": [256, 128, 64],
            "dropout": 0.25,
            "history": mlp_bin_hist,
        },
    )

    mlp_multi, mlp_multi_hist = train_deep_mlp(
        X_train,
        y_train_multi,
        X_val,
        y_val_multi,
        num_classes=n_classes,
        class_weights=cls_w_multi,
        epochs=mlp_epochs,
        batch_size=mlp_bs,
        lr=mlp_lr,
        patience=mlp_pat,
        device=device,
    )
    benchmarks["multiclass"]["DeepMLP"] = {
        "val": compute_multiclass_metrics(
            y_val_multi, predict_mlp_proba(mlp_multi, X_val, device=device)
        ),
        "test": compute_multiclass_metrics(
            y_test_multi, predict_mlp_proba(mlp_multi, X_test, device=device)
        ),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    benchmarks["latency_ms"]["DeepMLP"] = measure_inference_latency(
        lambda x: predict_mlp_proba(mlp_multi, x, device=device), X_test
    )
    save_torch_checkpoint(
        MODELS_DIR / "mlp_stage1_multiclass.pt",
        mlp_multi,
        {
            "input_dim": int(X_train.shape[1]),
            "output_dim": n_classes,
            "hidden_dims": [256, 128, 64],
            "dropout": 0.25,
            "classes": ALL_CLASSES,
            "history": mlp_multi_hist,
        },
    )
    logger.info(
        "DeepMLP done | Val Macro-F1=%.4f | Test Macro-F1=%.4f",
        benchmarks["multiclass"]["DeepMLP"]["val"]["macro_f1"],
        benchmarks["multiclass"]["DeepMLP"]["test"]["macro_f1"],
    )

    # ------------------------------------------------------------------
    # 6. Controlled SMOTE Ablation (Strictly inside X_train fold)
    # ------------------------------------------------------------------
    if cfg["stage1"].get("run_smote_ablation", True):
        logger.info("Running controlled SMOTE ablation on training fold...")
        counts = pd.Series(y_train_multi).value_counts().to_dict()
        # Upsample only rare classes up to target_min so memory stays bounded on 8GB RAM
        target_min = 6000
        sampling_strategy = {
            int(c): target_min for c, cnt in counts.items() if cnt < target_min
        }
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=seed,
            k_neighbors=5,
        )
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train_multi)
        X_train_sm = np.asarray(X_train_sm, dtype=np.float32)

        xgb_smote = XGBClassifier(
            **best_xgb_params,
            n_estimators=500,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            early_stopping_rounds=25,
            random_state=seed,
            n_jobs=-1,
        )
        xgb_smote.fit(
            X_train_sm,
            y_train_sm,
            eval_set=[(X_val, y_val_multi)],
            verbose=False,
        )
        smote_val = compute_multiclass_metrics(y_val_multi, xgb_smote.predict_proba(X_val))
        smote_test = compute_multiclass_metrics(y_test_multi, xgb_smote.predict_proba(X_test))

        rare_classes = ["Analysis", "Backdoor", "Shellcode", "Worms"]
        smote_report = {
            "sampling_strategy": {ALL_CLASSES[k]: v for k, v in sampling_strategy.items()},
            "train_rows_before": int(len(X_train)),
            "train_rows_after_smote": int(len(X_train_sm)),
            "class_weighted_xgboost": {
                "val_macro_f1": benchmarks["multiclass"]["XGBoost"]["val"]["macro_f1"],
                "test_macro_f1": benchmarks["multiclass"]["XGBoost"]["test"]["macro_f1"],
                "test_mcc": benchmarks["multiclass"]["XGBoost"]["test"]["mcc"],
                "test_fpr": benchmarks["multiclass"]["XGBoost"]["test"]["derived_binary"]["fpr"],
                "rare_class_test_recall": {
                    c: benchmarks["multiclass"]["XGBoost"]["test"]["per_class"][c]["recall"]
                    for c in rare_classes
                },
            },
            "smote_xgboost": {
                "val_macro_f1": smote_val["macro_f1"],
                "test_macro_f1": smote_test["macro_f1"],
                "test_mcc": smote_test["mcc"],
                "test_fpr": smote_test["derived_binary"]["fpr"],
                "rare_class_test_recall": {
                    c: smote_test["per_class"][c]["recall"] for c in rare_classes
                },
            },
        }
        with open(RESULTS_METRICS_DIR / "smote_ablation.json", "w", encoding="utf-8") as f:
            json.dump(smote_report, f, indent=2)
        benchmarks["smote_ablation"] = smote_report
        logger.info(
            "SMOTE ablation done | CW Test Macro-F1=%.4f vs SMOTE Test Macro-F1=%.4f",
            smote_report["class_weighted_xgboost"]["test_macro_f1"],
            smote_report["smote_xgboost"]["test_macro_f1"],
        )

    # Save full JSON and summary CSV tables
    with open(RESULTS_METRICS_DIR / "stage1_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(benchmarks, f, indent=2)

    bin_rows = []
    for model_name, m in benchmarks["binary"].items():
        d_val = m["val_default_0.50"]
        d_tst = m["test_default_0.50"]
        t2_tst = m["tuned_operating_points"]["fpr_2pct"]["test"]
        t5_tst = m["tuned_operating_points"]["fpr_5pct"]["test"]
        bin_rows.append(
            {
                "Model": model_name,
                "Val_F1@0.5": round(d_val["f1"], 4),
                "Test_Acc@0.5": round(d_tst["accuracy"], 4),
                "Test_F1@0.5": round(d_tst["f1"], 4),
                "Test_ROC_AUC": round(d_tst["roc_auc"], 4),
                "Test_PR_AUC": round(d_tst["pr_auc"], 4),
                "Test_FPR@0.5": round(d_tst["fpr"], 4),
                "Test_DR@2%ValFPR": round(t2_tst["detection_rate"], 4),
                "Test_FPR@2%ValFPR": round(t2_tst["fpr"], 4),
                "Test_DR@5%ValFPR": round(t5_tst["detection_rate"], 4),
                "Test_FPR@5%ValFPR": round(t5_tst["fpr"], 4),
            }
        )
    pd.DataFrame(bin_rows).to_csv(
        RESULTS_METRICS_DIR / "stage1_binary_summary.csv", index=False
    )

    mc_rows = []
    for model_name, m in benchmarks["multiclass"].items():
        lat = benchmarks["latency_ms"][model_name]
        mc_rows.append(
            {
                "Model": model_name,
                "Val_Acc": round(m["val"]["accuracy"], 4),
                "Val_Macro_F1": round(m["val"]["macro_f1"], 4),
                "Val_MCC": round(m["val"]["mcc"], 4),
                "Test_Acc": round(m["test"]["accuracy"], 4),
                "Test_Macro_F1": round(m["test"]["macro_f1"], 4),
                "Test_Weighted_F1": round(m["test"]["weighted_f1"], 4),
                "Test_Macro_PR_AUC": round(m["test"]["macro_pr_auc"], 4),
                "Test_MCC": round(m["test"]["mcc"], 4),
                "Test_Binary_FPR": round(m["test"]["derived_binary"]["fpr"], 4),
                "Single_Latency_ms": round(lat["single_flow_median_ms"], 3),
                "Batch_ms_per_flow": round(lat["batch_ms_per_flow"], 4),
            }
        )
    pd.DataFrame(mc_rows).to_csv(
        RESULTS_METRICS_DIR / "stage1_multiclass_summary.csv", index=False
    )

    return benchmarks


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train Stage 1 NIDS supervised classifiers.")
    parser.add_argument("--config", type=str, default="configs/final.yaml")
    parser.add_argument("--resume", action="store_true", help="Reuse already saved models if present.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_stage1_training(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
