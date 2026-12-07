"""Central configuration, paths, constants, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_METRICS_DIR = RESULTS_DIR / "metrics"
RESULTS_PLOTS_DIR = RESULTS_DIR / "plots"

ID_COL = "id"
BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"
CATEGORICAL_COLS = ["proto", "service", "state"]
NORMAL_CLASS = "Normal"

# Canonical class ordering with Normal strictly at index 0
ALL_CLASSES = [
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(ALL_CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(ALL_CLASSES)}

SEVERITY_HIGH = {"DoS", "Exploits", "Backdoor", "Shellcode", "Worms"}
SEVERITY_MEDIUM = {"Fuzzers", "Reconnaissance", "Analysis", "Generic"}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file (defaults to configs/final.yaml)."""
    path = Path(config_path) if config_path else CONFIGS_DIR / "final.yaml"
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs() -> None:
    """Ensure all standard output directories exist."""
    for d in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        RESULTS_METRICS_DIR,
        RESULTS_PLOTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:
        pass


def get_torch_device():
    """Auto-detect Apple Silicon MPS, CUDA, or fallback CPU.

    On macOS arm64 CPU, caps PyTorch intra-op threads to 1 to prevent OpenMP
    deadlocks when XGBoost/LightGBM (Homebrew libomp) share the same process.
    """
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(1)
    return torch.device("cpu")


def get_severity(attack_family: str, anomaly_ratio: float | None = None) -> str:
    """Map an attack family or anomaly score ratio to a SOC severity tier."""
    if attack_family == NORMAL_CLASS:
        return "Low"
    if attack_family in SEVERITY_HIGH:
        return "High"
    if attack_family in SEVERITY_MEDIUM:
        return "Medium"
    if anomaly_ratio is not None and anomaly_ratio >= 2.0:
        return "High"
    return "Medium"
