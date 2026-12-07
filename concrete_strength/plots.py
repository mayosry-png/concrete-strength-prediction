"""Figures for the README and the report. All plots are written as PNG."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    }
)
C_PRIMARY = "#1f4e79"
C_ACCENT = "#c0504d"
C_NEUTRAL = "#7f7f7f"


def _save(fig, name: str) -> str:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def target_distribution(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].hist(df[config.TARGET], bins=35, color=C_PRIMARY, edgecolor="white")
    axes[0].set_xlabel("Compressive strength (MPa)")
    axes[0].set_ylabel("Mix-age records")
    axes[0].set_title("Strength distribution (n=%d)" % len(df))
    bands = ["1-3 d", "4-7 d", "8-28 d", "29-90 d", ">90 d"]
    data = [df.loc[df["age"].map(_band) == b, config.TARGET] for b in bands]
    axes[1].boxplot(data, tick_labels=bands, widths=0.6, patch_artist=True,
                    boxprops=dict(facecolor="#c9d6e4", edgecolor=C_PRIMARY),
                    medianprops=dict(color=C_ACCENT, linewidth=1.6))
    axes[1].set_xlabel("Curing age band")
    axes[1].set_ylabel("Compressive strength (MPa)")
    axes[1].set_title("Strength by curing age")
    return _save(fig, "01_target_distribution.png")


def _band(age):
    if age <= 3:
        return "1-3 d"
    if age <= 7:
        return "4-7 d"
    if age <= 28:
        return "8-28 d"
    if age <= 90:
        return "29-90 d"
    return ">90 d"


def correlation_heatmap(df: pd.DataFrame) -> str:
    cols = config.RAW_FEATURES + [config.TARGET]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), [c.replace("_", " ") for c in cols])
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    ax.set_title("Spearman correlation, mix inputs vs strength")
    return _save(fig, "02_correlation_heatmap.png")


def age_and_ratio_effects(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    axes[0].scatter(df["age"], df[config.TARGET], s=12, alpha=0.45, color=C_PRIMARY, edgecolors="none")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Curing age (days, log scale)")
    axes[0].set_ylabel("Compressive strength (MPa)")
    axes[0].set_title("Strength gain with age")
    axes[0].axvline(28, color=C_ACCENT, linestyle="--", linewidth=1)
    axes[0].annotate("28 d (standard test age)", xy=(28, axes[0].get_ylim()[1] * 0.94),
                     xytext=(34, axes[0].get_ylim()[1] * 0.94), fontsize=8, color=C_ACCENT)

    wc = df["water"] / (df["cement"] + df["blast_furnace_slag"] + df["fly_ash"]).clip(lower=1e-6)
    axes[1].scatter(wc, df[config.TARGET], s=12, alpha=0.45, color=C_PRIMARY, edgecolors="none")
    axes[1].set_xlabel("Water / binder ratio (by mass)")
    axes[1].set_ylabel("Compressive strength (MPa)")
    axes[1].set_title("Abrams' law: strength falls as water/binder rises")
    axes[1].set_xlim(0.2, 1.2)
    return _save(fig, "03_age_and_water_binder.png")


def component_presence(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.2))
    for ax, col, label in zip(
        axes,
        ["blast_furnace_slag", "fly_ash", "superplasticizer"],
        ["Blast furnace slag", "Fly ash", "Superplasticizer"],
    ):
        present = df[col] > 0
        groups = [df.loc[~present, config.TARGET], df.loc[present, config.TARGET]]
        ax.boxplot(groups, tick_labels=[f"absent\n(n={int((~present).sum())})", f"present\n(n={int(present.sum())})"],
                   widths=0.55, patch_artist=True,
                   boxprops=dict(facecolor="#c9d6e4", edgecolor=C_PRIMARY),
                   medianprops=dict(color=C_ACCENT, linewidth=1.6))
        ax.set_title(label)
        ax.set_ylabel("Strength (MPa)" if col == "blast_furnace_slag" else "")
    return _save(fig, "04_component_presence.png")


def model_comparison(metrics: dict) -> str:
    grouped = metrics["splits"]["grouped"]["models"]
    names = [n for n in grouped if n != "dummy_mean"]
    rmse = [grouped[n]["test"]["rmse_mpa"] for n in names]
    cv = [grouped[n]["cv_rmse_mean"] for n in names]
    cv_std = [grouped[n]["cv_rmse_std"] for n in names]

    order = np.argsort(rmse)[::-1]
    names = [names[i] for i in order]
    rmse = [rmse[i] for i in order]
    cv = [cv[i] for i in order]
    cv_std = [cv_std[i] for i in order]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(names) + 1.9))
    ax.barh(y - 0.19, rmse, height=0.36, color=C_PRIMARY, label="Held-out test RMSE (unseen mixes)")
    ax.barh(y + 0.19, cv, height=0.36, color=C_NEUTRAL, xerr=cv_std, capsize=3,
            label="5-fold GroupKFold CV RMSE (train, mean +/- sd)")
    for yi, (r, c, sd) in enumerate(zip(rmse, cv, cv_std)):
        ax.text(r + 0.12, yi - 0.19, f"{r:.2f}", va="center", fontsize=8)
        ax.text(c + sd + 0.15, yi + 0.19, f"{c:.2f}", va="center", fontsize=8, color="#444444")
    ax.set_yticks(y, [n.replace("_", " ") for n in names])
    ax.set_xlabel("RMSE (MPa) - lower is better")
    ax.set_title("Model comparison on the grouped split")
    ax.set_xlim(0, max(max(rmse), max(cv)) * 1.22)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    return _save(fig, "05_model_comparison.png")


def parity_and_residuals(pred: pd.DataFrame, model_name: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    lims = [0, max(pred["y_true"].max(), pred["y_pred"].max()) * 1.05]
    axes[0].scatter(pred["y_true"], pred["y_pred"], s=18, alpha=0.6, color=C_PRIMARY, edgecolors="none")
    axes[0].plot(lims, lims, color=C_ACCENT, linewidth=1.2, label="perfect prediction")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_xlabel("Measured strength (MPa)")
    axes[0].set_ylabel("Predicted strength (MPa)")
    axes[0].set_title(f"Predicted vs measured - {model_name}")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")

    resid = pred["y_pred"] - pred["y_true"]
    axes[1].scatter(pred["y_pred"], resid, s=18, alpha=0.6, color=C_PRIMARY, edgecolors="none")
    axes[1].axhline(0, color=C_ACCENT, linewidth=1.2)
    axes[1].set_xlabel("Predicted strength (MPa)")
    axes[1].set_ylabel("Residual (predicted - measured, MPa)")
    axes[1].set_title("Residuals on unseen mixes")
    return _save(fig, "06_parity_and_residuals.png")


def error_by_age(pred: pd.DataFrame) -> str:
    pred = pred.copy()
    pred["band"] = pred["age"].map(_band)
    bands = ["1-3 d", "4-7 d", "8-28 d", "29-90 d", ">90 d"]
    bands = [b for b in bands if (pred["band"] == b).any()]
    stats = pred.groupby("band").apply(
        lambda g: pd.Series({"rmse": float(np.sqrt(np.mean((g["y_pred"] - g["y_true"]) ** 2))), "n": len(g)}),
        include_groups=False,
    ).reindex(bands)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(range(len(stats)), stats["rmse"], color=C_PRIMARY, width=0.55)
    for i, (r, n) in enumerate(zip(stats["rmse"], stats["n"])):
        ax.text(i, r + 0.15, f"{r:.2f} MPa\nn={int(n)}", ha="center", fontsize=8)
    ax.set_xticks(range(len(stats)), stats.index)
    ax.set_xlabel("Curing age band")
    ax.set_ylabel("RMSE (MPa)")
    ax.set_ylim(0, stats["rmse"].max() * 1.28)
    ax.set_title("Where the model is weakest, by curing age")
    return _save(fig, "07_error_by_age.png")


def permutation_importance_plot(names, means, stds, title: str) -> str:
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(7.4, 0.34 * len(means) + 1.6))
    ax.barh(range(len(means)), np.array(means)[order], xerr=np.array(stds)[order], capsize=3, color=C_PRIMARY)
    ax.set_yticks(range(len(means)), [names[i].replace("_", " ") for i in order])
    ax.set_xlabel("Increase in test RMSE when the feature is shuffled (MPa)")
    ax.set_title(title)
    return _save(fig, "08_permutation_importance.png")
