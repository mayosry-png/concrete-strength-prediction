"""Step 3: pick the winning model, refit it on every row, save the artifact.

Selection uses the grouped-protocol CV score (the honest one). The saved model is
refit on all rows so it uses every record available; the metrics kept in
reports/metrics.json are the held-out ones from step 2, never training scores.

Usage:
    python scripts/03_finalize_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_score

from concrete_strength import config, features, modeling


def main() -> None:
    df = pd.read_csv(config.PROCESSED_DATA_FILE)
    random_res = json.loads((config.REPORTS / "metrics_random.json").read_text())
    grouped_res = json.loads((config.REPORTS / "metrics_grouped.json").read_text())

    X, y = df[config.RAW_FEATURES], df[config.TARGET]
    groups = df["mix_id"]

    best_name = grouped_res["best_model_by_cv"]
    params = grouped_res["models"][best_name]["best_params"]

    final_pipe, _ = modeling.model_zoo()[best_name]
    final_pipe.set_params(**params)
    final_pipe.fit(X, y)

    config.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, config.MODEL_FILE)

    cv_full = cross_val_score(
        final_pipe,
        X,
        y,
        groups=groups,
        cv=GroupKFold(n_splits=config.CV_FOLDS),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )

    metrics = {
        "dataset": {
            "n_rows": int(len(df)),
            "n_mix_designs": int(df["mix_id"].nunique()),
            "n_input_features": len(config.RAW_FEATURES),
            "n_engineered_features": len(features.ENGINEERED_FEATURES),
            "target": config.TARGET,
            "source": "UCI ML Repository, Concrete Compressive Strength (Yeh 1998, donated 2007)",
            "citation": "I-Cheng Yeh, Cement and Concrete Research 28(12):1797-1808 (1998)",
        },
        "protocol": {
            "cv": f"GroupKFold({config.CV_FOLDS}) grouped by mix design, used for tuning and for selection",
            "splits": "80/20 twice: 'random' splits rows, 'grouped' splits whole mix designs",
            "selection_rule": "lowest GroupKFold CV RMSE on the training rows; test rows never choose the model",
            "search": "RandomizedSearchCV, n_iter=10 per model",
        },
        "splits": {"random": random_res, "grouped": grouped_res},
        "final_model": {
            "name": best_name,
            "artifact": str(config.MODEL_FILE.relative_to(config.REPO_ROOT)),
            "trained_on": f"all {len(df)} rows; metrics below are held-out, not training scores",
            "params": params,
            "cv_rmse_mean_mpa": round(float(-cv_full.mean()), 3),
            "cv_rmse_std_mpa": round(float(cv_full.std()), 3),
            "heldout_grouped_test": grouped_res["models"][best_name]["test"],
            "heldout_random_test": random_res["models"][best_name]["test"],
            "error_by_age_band": grouped_res.get("error_by_age_band", {}),
            "permutation_importance": grouped_res.get("permutation_importance", {}),
        },
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2))

    fm = metrics["final_model"]
    print(f"Best model (grouped protocol): {best_name}")
    print(f"  params: {params}")
    print(
        f"  held-out unseen mixes : RMSE {fm['heldout_grouped_test']['rmse_mpa']:.2f} MPa, "
        f"MAE {fm['heldout_grouped_test']['mae_mpa']:.2f} MPa, R2 {fm['heldout_grouped_test']['r2']:.3f}"
    )
    print(
        f"  held-out random split : RMSE {fm['heldout_random_test']['rmse_mpa']:.2f} MPa, "
        f"R2 {fm['heldout_random_test']['r2']:.3f}"
    )
    print(f"  5-fold GroupKFold CV  : RMSE {fm['cv_rmse_mean_mpa']:.2f} +/- {fm['cv_rmse_std_mpa']:.2f} MPa")
    print(f"Saved {config.MODEL_FILE}")
    print(f"Saved {config.METRICS_FILE}")


if __name__ == "__main__":
    main()
