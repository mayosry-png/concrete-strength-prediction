"""Step 2: fit and score every candidate model under one split strategy.

Run once per strategy so each stage stays short and restartable:

    python scripts/02_train.py --strategy random
    python scripts/02_train.py --strategy grouped

Each run writes reports/metrics_<strategy>.json. The grouped run also writes the
held-out predictions used by the figures. Model selection uses GroupKFold
cross-validation on the training rows only, so the test set never picks the model.

Usage:
    python scripts/02_train.py --strategy {random,grouped}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from concrete_strength import config, data, features, modeling


def load_data() -> pd.DataFrame:
    if config.PROCESSED_DATA_FILE.exists():
        return pd.read_csv(config.PROCESSED_DATA_FILE)
    df = data.clean()
    data.write_processed(df)
    return df


def run(strategy: str) -> dict:
    df = load_data()
    X, y = df[config.RAW_FEATURES], df[config.TARGET]
    groups = df["mix_id"]

    train_idx, test_idx = modeling.split_indices(df, strategy)
    if strategy == "grouped":
        modeling.check_split_disjoint(df, train_idx, test_idx)

    X_tr, y_tr, g_tr = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]

    per_model: dict = {}
    fitted: dict = {}
    for name, (pipe, grid) in modeling.model_zoo().items():
        t0 = time.time()
        est, cv_summary, best_params = modeling.tune(pipe, grid, X_tr, y_tr, g_tr, n_iter=10)
        test_metrics = modeling.regression_metrics(y_te, est.predict(X_te))
        per_model[name] = {
            **cv_summary,
            "test": test_metrics,
            "best_params": best_params,
            "fit_seconds": round(time.time() - t0, 1),
        }
        fitted[name] = est
        print(
            f"[{strategy:7s}] {name:24s} cv {cv_summary['cv_rmse_mean']:.2f} +/- "
            f"{cv_summary['cv_rmse_std']:.2f} | test RMSE {test_metrics['rmse_mpa']:.2f} MPa "
            f"R2 {test_metrics['r2']:.3f}  ({per_model[name]['fit_seconds']}s)",
            flush=True,
        )

    candidates = [n for n in per_model if n != "dummy_mean"]
    best = min(candidates, key=lambda n: per_model[n]["cv_rmse_mean"])

    result = {
        "strategy": strategy,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_mix_train": int(df.iloc[train_idx]["mix_id"].nunique()),
        "n_mix_test": int(df.iloc[test_idx]["mix_id"].nunique()),
        "best_model_by_cv": best,
        "models": per_model,
    }

    if strategy == "grouped":
        pred = pd.DataFrame(
            {
                "mix_id": df.iloc[test_idx]["mix_id"].to_numpy(),
                "age": df.iloc[test_idx]["age"].to_numpy(),
                "y_true": y_te.to_numpy(),
                "y_pred": fitted[best].predict(X_te),
            }
        )
        pred["residual"] = pred["y_pred"] - pred["y_true"]
        pred.to_csv(config.REPORTS / "predictions_grouped_test.csv", index=False)

        pred["band"] = pred["age"].map(modeling.age_band)
        band = (
            pred.groupby("band")
            .apply(
                lambda g: pd.Series(
                    {
                        "n": len(g),
                        "rmse_mpa": float(np.sqrt(np.mean(g["residual"] ** 2))),
                        "mae_mpa": float(np.mean(np.abs(g["residual"]))),
                        "mean_bias_mpa": float(np.mean(g["residual"])),
                    }
                ),
                include_groups=False,
            )
            .reindex(["1-3 d", "4-7 d", "8-28 d", "29-90 d", ">90 d"])
            .dropna(how="all")
        )
        result["error_by_age_band"] = {
            idx: {k: (int(v) if k == "n" else round(float(v), 3)) for k, v in row.items()}
            for idx, row in band.iterrows()
        }

        imp = permutation_importance(
            fitted[best],
            X_te,
            y_te,
            n_repeats=20,
            random_state=config.RANDOM_STATE,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        result["permutation_importance"] = {
            "n_repeats": 20,
            "on": "held-out mixes; increase in RMSE (MPa) when one raw input is shuffled (positive means the model relies on it)",
            "features": [
                {"feature": f, "mean": round(float(m), 4), "std": round(float(s), 4)}
                for f, m, s in zip(X_te.columns, imp.importances_mean, imp.importances_std)
            ],
        }

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS / f"metrics_{strategy}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"best by CV: {best} -> wrote {out}", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["random", "grouped"], required=True)
    args = p.parse_args()
    run(args.strategy)


if __name__ == "__main__":
    main()
