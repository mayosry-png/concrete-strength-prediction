"""Splitting, model definitions, tuning and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, features


# --------------------------------------------------------------------------- splits
def split_indices(df: pd.DataFrame, strategy: str, seed: int = config.RANDOM_STATE):
    """Return (train_idx, test_idx) for one of two split strategies.

    "random"  : plain 80/20 row split. The usual practice in papers on this dataset,
                but optimistic: the same mix design usually appears in both halves at
                different curing ages, so the model partly memorises mixes.
    "grouped" : 80/20 split on mix_id. Every test mix is a mix the model has never
                seen, which is the situation a site engineer faces when checking a
                new mix design.
    """
    idx = np.arange(len(df))
    if strategy == "random":
        return train_test_split(idx, test_size=config.TEST_SIZE, random_state=seed)
    if strategy == "grouped":
        gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
        return next(gss.split(idx, groups=df["mix_id"].to_numpy()))
    raise ValueError(f"unknown split strategy: {strategy}")


def check_split_disjoint(df: pd.DataFrame, train_idx, test_idx) -> int:
    """Guard rail for the grouped split: count mix ids that appear in both halves."""
    overlap = set(df.iloc[train_idx]["mix_id"]) & set(df.iloc[test_idx]["mix_id"])
    if overlap:
        raise AssertionError(f"{len(overlap)} mix ids leak across the split")
    return len(overlap)


# --------------------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse_mpa": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae_mpa": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "median_abs_error_mpa": float(np.median(np.abs(y_true - y_pred))),
        "n": int(len(y_true)),
    }


def age_band(age: float) -> str:
    if age <= 3:
        return "1-3 d"
    if age <= 7:
        return "4-7 d"
    if age <= 28:
        return "8-28 d"
    if age <= 90:
        return "29-90 d"
    return ">90 d"


# --------------------------------------------------------------------------- models
def _pipe(model, columns, scale: bool = False) -> Pipeline:
    steps = [("features", features.FeatureBuilder(columns))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def model_zoo() -> dict:
    """name -> (pipeline, random-search space). Every pipeline takes raw mix columns."""
    raw = config.RAW_FEATURES
    eng = features.ALL_FEATURES
    rs = config.RANDOM_STATE

    return {
        "dummy_mean": (_pipe(DummyRegressor(strategy="mean"), raw), {}),
        "linear_raw": (_pipe(LinearRegression(), raw, scale=True), {}),
        "ridge_engineered": (
            _pipe(Ridge(random_state=rs), eng, scale=True),
            {"model__alpha": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
        ),
        "random_forest": (
            _pipe(RandomForestRegressor(n_estimators=300, random_state=rs, n_jobs=-1), eng),
            {
                "model__max_depth": [None, 8, 12, 16, 20],
                "model__min_samples_leaf": [1, 2, 3, 5, 8],
                "model__max_features": [1.0, 0.6, 0.4, 0.25],
            },
        ),
        "gradient_boosting": (
            _pipe(GradientBoostingRegressor(random_state=rs), eng),
            {
                "model__n_estimators": [200, 400],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [1, 3, 5],
                "model__subsample": [0.7, 0.85, 1.0],
            },
        ),
        "hist_gradient_boosting": (
            _pipe(HistGradientBoostingRegressor(random_state=rs), eng),
            {
                "model__learning_rate": [0.02, 0.04, 0.07, 0.1],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [5, 10, 20],
                "model__l2_regularization": [0.0, 0.5, 2.0],
                "model__max_iter": [300, 600],
            },
        ),
    }


def tune(pipeline, param_dist: dict, X, y, groups, n_iter: int = 25, seed: int = config.RANDOM_STATE):
    """Fit one candidate, tuning with GroupKFold so a mix is never scored on its own rows.

    Returns (fitted_estimator, cv_summary, best_params).
    """
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    if not param_dist:
        scores = cross_val_score(pipeline, X, y, groups=groups, cv=cv,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        pipeline.fit(X, y)
        return pipeline, {"cv_rmse_mean": float(-scores.mean()), "cv_rmse_std": float(scores.std())}, {}

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    best = search.best_params_
    clean = {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in best.items()}
    return (
        search.best_estimator_,
        {
            "cv_rmse_mean": float(-search.best_score_),
            "cv_rmse_std": float(search.cv_results_["std_test_score"][search.best_index_]),
        },
        clean,
    )
