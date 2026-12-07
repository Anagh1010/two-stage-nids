"""Two-Stage Cascaded Hybrid NIDS package."""

# On macOS arm64, initializing XGBoost's OpenMP runtime before PyTorch prevents
# libomp/libiomp5 initialization conflicts when both libraries share a process.
try:
    import xgboost as _xgboost  # noqa: F401
except ImportError:
    pass
