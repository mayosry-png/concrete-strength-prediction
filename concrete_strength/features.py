"""Feature engineering grounded in concrete mix-design practice.

Raw weights alone are hard for a linear model because strength depends on ratios,
not absolute quantities. The extra columns encode the two relationships every
concrete technologist reasons about:

* water/binder ratio (Abrams' law, 1918): lower ratio -> higher strength.
* binder content and paste volume: how much cementitious material is available.
* logarithmic age: strength gain is fast in the first days and flattens after
  ~28 days, so log(age) is much closer to linear in strength than age itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

ENGINEERED_FEATURES = [
    "total_binder",
    "water_binder_ratio",
    "water_cement_ratio",
    "total_aggregate",
    "aggregate_binder_ratio",
    "paste_fraction",
    "superplasticizer_per_binder",
    "log_age",
]

# Everything a tree model gets to use.
ALL_FEATURES = config.RAW_FEATURES + ENGINEERED_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added (never drops rows)."""
    out = df.copy()
    eps = 1e-6  # binder can legitimately be small; avoid dividing by zero
    binder = out["cement"] + out["blast_furnace_slag"] + out["fly_ash"]
    aggregate = out["coarse_aggregate"] + out["fine_aggregate"]

    out["total_binder"] = binder
    out["water_binder_ratio"] = out["water"] / binder.clip(lower=eps)
    out["water_cement_ratio"] = out["water"] / out["cement"].clip(lower=eps)
    out["total_aggregate"] = aggregate
    out["aggregate_binder_ratio"] = aggregate / binder.clip(lower=eps)
    out["paste_fraction"] = (binder + out["water"]) / (binder + out["water"] + aggregate).clip(lower=eps)
    out["superplasticizer_per_binder"] = out["superplasticizer"] / binder.clip(lower=eps)
    out["log_age"] = np.log1p(out["age"])
    return out


def feature_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select model inputs, adding engineered columns if they are not present yet."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        df = add_engineered_features(df)
    return df[columns]


from sklearn.base import BaseEstimator, TransformerMixin


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer: raw mix columns in, numeric feature matrix out.

    Putting feature construction inside the pipeline keeps cross-validation honest
    (nothing is fitted on the test fold) and makes the saved model a single object
    that takes raw mix designs.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        self.columns_ = list(self.columns) if self.columns is not None else ALL_FEATURES
        missing = [c for c in config.RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"missing raw input column(s): {missing}")
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        X = add_engineered_features(X) if not set(self.columns_).issubset(X.columns) else X
        return X[self.columns_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_, dtype=object)
