"""Load, validate and clean the UCI Concrete Compressive Strength dataset.

Source: I-Cheng Yeh, "Modeling of strength of high performance concrete using
artificial neural networks", Cement and Concrete Research, Vol. 28, No. 12,
pp. 1797-1808 (1998). Dataset donated 2007-08-03, 1030 records, 8 inputs.
"""
from __future__ import annotations

import pandas as pd

from . import config

# Physical plausibility bounds used by validate(). Generous on purpose: the point
# is to catch a broken file or a swapped column, not to police mix designs.
EXPECTED_ROWS = 1030
BOUNDS = {
    "cement": (0, 700),
    "blast_furnace_slag": (0, 500),
    "fly_ash": (0, 400),
    "water": (0, 400),
    "superplasticizer": (0, 60),
    "coarse_aggregate": (0, 1300),
    "fine_aggregate": (0, 1100),
    "age": (1, 365),
    "compressive_strength_mpa": (0, 120),
}


def load_raw(path=config.RAW_DATA_FILE) -> pd.DataFrame:
    """Read the original .xls exactly as distributed by UCI."""
    df = pd.read_excel(path)
    df = df.rename(columns=config.COLUMN_MAP)
    missing = [c for c in config.RAW_FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) missing from raw file: {missing}")
    return df[config.RAW_FEATURES + [config.TARGET]].astype("float64")


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Fail loudly if the data stops looking like the dataset we published against."""
    problems = []
    if len(df) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(df)}")
    n_null = int(df.isna().sum().sum())
    if n_null:
        problems.append(f"{n_null} missing values")
    for col, (lo, hi) in BOUNDS.items():
        if col not in df.columns:
            problems.append(f"missing column {col}")
            continue
        if df[col].min() < lo or df[col].max() > hi:
            problems.append(
                f"{col} outside plausible range [{lo}, {hi}]: "
                f"min={df[col].min():.3f}, max={df[col].max():.3f}"
            )
    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))
    return df


def add_mix_id(df: pd.DataFrame) -> pd.DataFrame:
    """Give every distinct mix design an id so the same mix can be traced across ages.

    Two rows share a mix id when all seven component weights match to 3 decimals.
    Age is deliberately excluded: the dataset tests one mix at several curing ages,
    and those rows must stay together in cross-validation (see README, leakage note).
    """
    df = df.copy()
    key = df[config.MIX_COMPONENTS].round(3).astype(str).agg("|".join, axis=1)
    df["mix_id"] = pd.factorize(key)[0]
    return df


def clean(path=config.RAW_DATA_FILE) -> pd.DataFrame:
    """Full load -> validate -> de-duplicate -> add mix id."""
    df = load_raw(path)
    validate(df)
    # 25 rows are byte-identical repeats of another record; keeping them would
    # silently double-weight those mixes. Drop exact duplicates only.
    n_before = len(df)
    df = df.drop_duplicates(subset=config.RAW_FEATURES + [config.TARGET]).reset_index(drop=True)
    df.attrs["n_duplicates_removed"] = n_before - len(df)
    return add_mix_id(df)


def write_processed(df: pd.DataFrame, path=config.PROCESSED_DATA_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
