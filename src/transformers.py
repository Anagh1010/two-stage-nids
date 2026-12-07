"""Reusable scikit-learn custom transformers (isolated from __main__ for clean joblib pickling)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """Element-wise signed log1p transform: sign(x) * ln(1 + |x|)."""

    def fit(self, X: Any, y: Any = None) -> "SignedLog1pTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        transformed = np.sign(arr) * np.log1p(np.abs(arr))
        return transformed.astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
