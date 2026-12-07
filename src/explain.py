"""Phase 5: Explainable AI (TreeSHAP for Stage 1, per-feature MSE for Stage 2) + replay cache."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from src.config import (
    ALL_CLASSES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    ensure_dirs,
    load_config,
    set_seed,
)
from src.models_torch import compute_reconstruction_errors, load_autoencoder_checkpoint
from src.preprocessing import load_processed_splits

logger = logging.getLogger(__name__)

# Curated analyst-friendly descriptions for key UNSW-NB15 telemetry attributes
CURATED_DESCRIPTIONS: dict[str, str] = {
    "dur": "Total connection duration (seconds)",
    "proto": "Network transport protocol (e.g., tcp, udp, arp)",
    "service": "Application-layer service (e.g., http, dns, ftp, ssh)",
    "state": "Connection state flag (e.g., FIN, INT, CON, REQ)",
    "spkts": "Source-to-destination packet count",
    "dpkts": "Destination-to-source packet count",
    "sbytes": "Source-to-destination transaction bytes",
    "dbytes": "Destination-to-source transaction bytes",
    "rate": "Packets per second transfer rate",
    "sttl": "Source-to-destination Time-To-Live (TTL)",
    "dttl": "Destination-to-source Time-To-Live (TTL)",
    "sload": "Source outbound bandwidth (bits per second)",
    "dload": "Destination inbound bandwidth (bits per second)",
    "sloss": "Source packets retransmitted or dropped",
    "dloss": "Destination packets retransmitted or dropped",
    "sinpkt": "Source inter-packet arrival time (ms)",
    "dinpkt": "Destination inter-packet arrival time (ms)",
    "sjit": "Source jitter (ms)",
    "djit": "Destination jitter (ms)",
    "swin": "Source TCP window advertisement size",
    "dwin": "Destination TCP window advertisement size",
    "stcpb": "Source TCP base sequence number",
    "dtcpb": "Destination TCP base sequence number",
    "tcprtt": "TCP connection setup round-trip time",
    "synack": "TCP time between SYN and SYN-ACK packets",
    "ackdat": "TCP time between SYN-ACK and ACK packets",
    "smean": "Mean packet size transmitted by source",
    "dmean": "Mean packet size transmitted by destination",
    "trans_depth": "HTTP pipelined request depth",
    "response_body_len": "HTTP uncompressed response body size",
    "ct_srv_src": "Connections sharing same service & source IP (last 100)",
    "ct_state_ttl": "Connections matching same state & TTL range",
    "ct_dst_ltm": "Connections to same destination IP (last 100)",
    "ct_src_dport_ltm": "Connections with same source IP & dest port (last 100)",
    "ct_dst_sport_ltm": "Connections with same dest IP & source port (last 100)",
    "ct_dst_src_ltm": "Connections between same source & dest IP pair (last 100)",
    "is_ftp_login": "Whether FTP session used user/password login",
    "ct_ftp_cmd": "Number of flows carrying an FTP command",
    "ct_flw_http_mthd": "Number of flows containing HTTP GET/POST methods",
    "ct_src_ltm": "Connections from same source IP (last 100)",
    "ct_srv_dst": "Connections sharing same service & dest IP (last 100)",
    "is_sm_ips_ports": "Source & destination IP and port are identical",
    "byte_ratio": "Outbound-to-inbound byte asymmetry: sbytes / (dbytes + 1)",
    "pkt_ratio": "Outbound-to-inbound packet asymmetry: spkts / (dpkts + 1)",
    "load_ratio": "Outbound-to-inbound bandwidth ratio: sload / (dload + 1)",
    "ttl_diff": "TTL asymmetry between source and destination (sttl - dttl)",
    "loss_ratio": "Fraction of retransmitted/dropped packets across flow",
    "bytes_per_pkt_src": "Mean outbound bytes per packet: sbytes / (spkts + 1)",
    "bytes_per_pkt_dst": "Mean inbound bytes per packet: dbytes / (dpkts + 1)",
}


def load_feature_descriptions(
    features_csv: Path | None = None,
) -> dict[str, str]:
    """Load UNSW-NB15 feature descriptions merged with curated SOC summaries."""
    desc = dict(CURATED_DESCRIPTIONS)
    csv_path = features_csv or (DATA_RAW_DIR / "NUSW-NB15_features.csv")
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, encoding="cp1252")
            df.columns = [c.strip() for c in df.columns]
            if "Name" in df.columns and "Description" in df.columns:
                for _, row in df.iterrows():
                    name = str(row["Name"]).strip().lower()
                    if name not in desc and pd.notna(row["Description"]):
                        desc[name] = str(row["Description"]).strip()
        except Exception as exc:
            logger.warning("Could not parse %s: %s", csv_path, exc)
    return desc


def _extract_class_shap_matrix(
    raw_shap: Any,
    target_class_indices: np.ndarray,
) -> np.ndarray:
    """Normalize SHAP multiclass outputs across SHAP versions into shape (N, D)."""
    n = len(target_class_indices)
    if isinstance(raw_shap, list):
        # Older SHAP format: list of C arrays each (N, D)
        d = raw_shap[0].shape[1]
        out = np.empty((n, d), dtype=np.float32)
        for i in range(n):
            out[i] = raw_shap[int(target_class_indices[i])][i]
        return out

    arr = np.asarray(raw_shap, dtype=np.float32)
    if arr.ndim == 3:
        # Newer SHAP format: (N, D, C)
        return arr[np.arange(n), :, target_class_indices]
    if arr.ndim == 2:
        # Binary or already indexed
        return arr
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def aggregate_to_raw_features(
    vec_transformed: np.ndarray,
    feature_group_map: dict[str, list[int]],
) -> dict[str, float]:
    """Sum transformed-space attributions/errors across OHE dummies back to 42 raw features."""
    return {
        raw_name: float(np.sum(vec_transformed[idxs]))
        for raw_name, idxs in feature_group_map.items()
    }


class HybridNIDSExplainer:
    """Unified XAI module for Stage 1 (TreeSHAP) and Stage 2 (Autoencoder per-feature MSE)."""

    def __init__(
        self,
        xgb_model: Any,
        ae_model: Any,
        feature_group_map: dict[str, list[int]],
        benign_numeric_stats: dict[str, dict[str, float]] | None = None,
        descriptions: dict[str, str] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.xgb_model = xgb_model
        self.ae_model = ae_model
        self.feature_group_map = feature_group_map
        self.benign_numeric_stats = benign_numeric_stats or {}
        self.descriptions = descriptions or load_feature_descriptions()
        self.device = device or torch.device("cpu")
        self.tree_explainer = shap.TreeExplainer(xgb_model)

    def explain_stage1_single(
        self,
        x_transformed: np.ndarray,
        target_class_idx: int,
        raw_row: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Compute top-K TreeSHAP positive drivers for one flow and predicted attack class."""
        x2d = np.asarray(x_transformed, dtype=np.float32).reshape(1, -1)
        raw_sv = self.tree_explainer.shap_values(x2d)
        sv_1d = _extract_class_shap_matrix(raw_sv, np.array([target_class_idx]))[0]
        grouped = aggregate_to_raw_features(sv_1d, self.feature_group_map)

        positives = [(f, v) for f, v in grouped.items() if v > 0]
        if len(positives) >= top_k:
            ranked = sorted(positives, key=lambda kv: -kv[1])[:top_k]
        else:
            ranked = sorted(grouped.items(), key=lambda kv: -abs(kv[1]))[:top_k]

        drivers = []
        for feat, val in ranked:
            raw_val = raw_row.get(feat) if raw_row else None
            if isinstance(raw_val, (np.floating, float)):
                raw_val = round(float(raw_val), 4)
            elif isinstance(raw_val, (np.integer, int)):
                raw_val = int(raw_val)
            drivers.append(
                {
                    "feature": feat,
                    "shap_value": round(float(val), 4),
                    "raw_value": raw_val,
                    "description": self.descriptions.get(feat, feat),
                }
            )
        return drivers

    def explain_stage1_batch(
        self,
        X_transformed: np.ndarray,
        target_class_indices: np.ndarray,
        raw_df: pd.DataFrame | None = None,
        top_k: int = 3,
        chunk_size: int = 512,
    ) -> list[list[dict[str, Any]]]:
        """Compute top-K TreeSHAP drivers in memory-safe chunks."""
        X_arr = np.asarray(X_transformed, dtype=np.float32)
        n = len(X_arr)
        results: list[list[dict[str, Any]]] = []
        raw_names = list(self.feature_group_map.keys())
        group_indices = [self.feature_group_map[name] for name in raw_names]

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            raw_sv = self.tree_explainer.shap_values(X_arr[start:end])
            sv_mat = _extract_class_shap_matrix(
                raw_sv, target_class_indices[start:end]
            )
            # Aggregate OHE groups into shape (chunk, 42)
            agg = np.column_stack(
                [sv_mat[:, idxs].sum(axis=1) for idxs in group_indices]
            )
            for local_i in range(end - start):
                row_agg = agg[local_i]
                pos_idx = np.where(row_agg > 0)[0]
                if len(pos_idx) >= top_k:
                    top_idx = pos_idx[np.argsort(-row_agg[pos_idx])[:top_k]]
                else:
                    top_idx = np.argsort(-np.abs(row_agg))[:top_k]

                raw_row = (
                    raw_df.iloc[start + local_i].to_dict() if raw_df is not None else None
                )
                drivers = []
                for f_idx in top_idx:
                    feat = raw_names[int(f_idx)]
                    raw_val = raw_row.get(feat) if raw_row else None
                    if isinstance(raw_val, (np.floating, float)):
                        raw_val = round(float(raw_val), 4)
                    elif isinstance(raw_val, (np.integer, int)):
                        raw_val = int(raw_val)
                    drivers.append(
                        {
                            "feature": feat,
                            "shap_value": round(float(row_agg[f_idx]), 4),
                            "raw_value": raw_val,
                            "description": self.descriptions.get(feat, feat),
                        }
                    )
                results.append(drivers)
        return results

    def explain_stage2_single(
        self,
        x_transformed: np.ndarray,
        raw_row: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Compute Stage 2 MSE and top-K deviating telemetry features for one flow."""
        x2d = np.asarray(x_transformed, dtype=np.float32).reshape(1, -1)
        mse, sq_err = compute_reconstruction_errors(
            self.ae_model, x2d, device=self.device, return_per_feature=True
        )
        grouped = aggregate_to_raw_features(sq_err[0], self.feature_group_map)
        total_err = max(sum(grouped.values()), 1e-12)
        ranked = sorted(grouped.items(), key=lambda kv: -kv[1])[:top_k]

        drivers = []
        for feat, err_val in ranked:
            raw_val = raw_row.get(feat) if raw_row else None
            if isinstance(raw_val, (np.floating, float)):
                raw_val = round(float(raw_val), 4)
            elif isinstance(raw_val, (np.integer, int)):
                raw_val = int(raw_val)
            b_stats = self.benign_numeric_stats.get(feat)
            drivers.append(
                {
                    "feature": feat,
                    "mse_contribution": round(float(err_val), 4),
                    "share_pct": round(float(err_val / total_err * 100.0), 1),
                    "raw_value": raw_val,
                    "benign_median": (
                        round(float(b_stats["median"]), 4) if b_stats else None
                    ),
                    "description": self.descriptions.get(feat, feat),
                }
            )
        return float(mse[0]), drivers

    def explain_stage2_batch(
        self,
        X_transformed: np.ndarray,
        raw_df: pd.DataFrame | None = None,
        top_k: int = 3,
    ) -> tuple[np.ndarray, list[list[dict[str, Any]]]]:
        """Compute aggregate MSE and top-K per-feature MSE drivers across a batch."""
        mse_all, sq_all = compute_reconstruction_errors(
            self.ae_model,
            X_transformed,
            device=self.device,
            return_per_feature=True,
        )
        raw_names = list(self.feature_group_map.keys())
        group_indices = [self.feature_group_map[name] for name in raw_names]
        agg = np.column_stack(
            [sq_all[:, idxs].sum(axis=1) for idxs in group_indices]
        )
        totals = np.maximum(agg.sum(axis=1), 1e-12)

        all_drivers: list[list[dict[str, Any]]] = []
        for i in range(len(X_transformed)):
            top_idx = np.argsort(-agg[i])[:top_k]
            raw_row = raw_df.iloc[i].to_dict() if raw_df is not None else None
            drivers = []
            for f_idx in top_idx:
                feat = raw_names[int(f_idx)]
                err_val = float(agg[i, f_idx])
                raw_val = raw_row.get(feat) if raw_row else None
                if isinstance(raw_val, (np.floating, float)):
                    raw_val = round(float(raw_val), 4)
                elif isinstance(raw_val, (np.integer, int)):
                    raw_val = int(raw_val)
                b_stats = self.benign_numeric_stats.get(feat)
                drivers.append(
                    {
                        "feature": feat,
                        "mse_contribution": round(err_val, 4),
                        "share_pct": round(err_val / float(totals[i]) * 100.0, 1),
                        "raw_value": raw_val,
                        "benign_median": (
                            round(float(b_stats["median"]), 4) if b_stats else None
                        ),
                        "description": self.descriptions.get(feat, feat),
                    }
                )
            all_drivers.append(drivers)
        return mse_all, all_drivers


def build_dashboard_replay_cache(
    cfg: dict[str, Any],
    n_stream_samples: int = 4000,
) -> None:
    """Precompute test replay caches (standard + Backdoor zero-day) with XAI drivers."""
    ensure_dirs()
    seed = int(cfg["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)

    splits, metadata = load_processed_splits()
    X_test = splits["X_test"]
    test_raw_df = pd.read_parquet(DATA_PROCESSED_DIR / "test_raw.parquet")
    primary_zd = str(cfg["cascade"]["primary_zero_day_class"])

    # Build a rich replay index set: stratified sample + ALL primary zero-day test flows
    zd_indices = np.where(test_raw_df["attack_cat"].to_numpy() == primary_zd)[0]
    non_zd_indices = np.where(test_raw_df["attack_cat"].to_numpy() != primary_zd)[0]
    sampled_non_zd = rng.choice(
        non_zd_indices,
        size=min(n_stream_samples, len(non_zd_indices)),
        replace=False,
    )
    selected_idx = np.sort(np.concatenate([sampled_non_zd, zd_indices]))
    X_sel = X_test[selected_idx]
    raw_sel = test_raw_df.iloc[selected_idx].reset_index(drop=True)

    torch.set_num_threads(1)
    device = torch.device("cpu")
    ae_model, _ = load_autoencoder_checkpoint(
        MODELS_DIR / "autoencoder_stage2.pt", device=device
    )

    modes = [
        (
            "standard",
            MODELS_DIR / "xgboost_stage1.joblib",
            DATA_PROCESSED_DIR / "dashboard_replay_standard.parquet",
        ),
        (
            f"zeroday_{primary_zd.lower()}",
            MODELS_DIR / f"xgboost_stage1_zeroday_{primary_zd.lower()}.joblib",
            DATA_PROCESSED_DIR / "dashboard_replay_zeroday.parquet",
        ),
    ]

    for mode_name, model_path, out_path in modes:
        logger.info("Precomputing dashboard replay cache [%s] for %d flows...", mode_name, len(X_sel))
        bundle = joblib.load(model_path)
        xgb_multi = bundle["multiclass"]
        classes = list(bundle["classes"])

        probs = xgb_multi.predict_proba(X_sel).astype(np.float32)
        p_attack = 1.0 - probs[:, 0]
        atk_probs = probs[:, 1:]
        best_atk_rel = np.argmax(atk_probs, axis=1)
        best_atk_idx = best_atk_rel + 1
        best_atk_prob = atk_probs[np.arange(len(X_sel)), best_atk_rel]
        best_atk_family = [classes[int(i)] for i in best_atk_idx]

        explainer = HybridNIDSExplainer(
            xgb_model=xgb_multi,
            ae_model=ae_model,
            feature_group_map=metadata["feature_group_map"],
            benign_numeric_stats=metadata["benign_numeric_stats"],
            device=device,
        )
        s1_drivers = explainer.explain_stage1_batch(
            X_sel, best_atk_idx, raw_df=raw_sel, top_k=3, chunk_size=512
        )
        s2_mse, s2_drivers = explainer.explain_stage2_batch(
            X_sel, raw_df=raw_sel, top_k=3
        )

        cache_df = raw_sel.copy()
        cache_df["test_row_idx"] = selected_idx
        cache_df["p_attack"] = p_attack.astype(np.float32)
        cache_df["best_attack_idx"] = best_atk_idx.astype(np.int32)
        cache_df["best_attack_family"] = best_atk_family
        cache_df["best_attack_prob"] = best_atk_prob.astype(np.float32)
        cache_df["stage2_mse"] = s2_mse.astype(np.float32)
        cache_df["stage1_probs_json"] = [
            json.dumps({c: round(float(probs[i, j]), 4) for j, c in enumerate(classes)})
            for i in range(len(X_sel))
        ]
        cache_df["stage1_top3_json"] = [json.dumps(d) for d in s1_drivers]
        cache_df["stage2_top3_json"] = [json.dumps(d) for d in s2_drivers]

        cache_df.to_parquet(out_path, index=False)
        logger.info("Saved %s (%d rows)", out_path, len(cache_df))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build dashboard replay & XAI cache.")
    parser.add_argument("--config", type=str, default="configs/final.yaml")
    parser.add_argument("--n-samples", type=int, default=4000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_dashboard_replay_cache(cfg, n_stream_samples=args.n_samples)


if __name__ == "__main__":
    main()
