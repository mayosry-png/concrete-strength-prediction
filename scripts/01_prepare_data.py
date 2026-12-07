"""Step 1: read the raw UCI file, validate it, de-duplicate, and write the clean CSV.

Usage:
    python scripts/01_prepare_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from concrete_strength import config, data


def main() -> None:
    df = data.clean()
    data.write_processed(df)

    summary = {
        "n_rows": int(len(df)),
        "n_mix_designs": int(df["mix_id"].nunique()),
        "n_duplicate_rows_removed": int(df.attrs.get("n_duplicates_removed", 0)),
        "age_values_days": sorted(int(a) for a in df["age"].unique()),
        "target": {
            "mean_mpa": round(float(df[config.TARGET].mean()), 3),
            "std_mpa": round(float(df[config.TARGET].std()), 3),
            "min_mpa": round(float(df[config.TARGET].min()), 3),
            "max_mpa": round(float(df[config.TARGET].max()), 3),
        },
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "data_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Wrote {config.PROCESSED_DATA_FILE}  ({summary['n_rows']} rows, "
          f"{summary['n_mix_designs']} distinct mix designs)")
    print(f"Removed {summary['n_duplicate_rows_removed']} exact duplicate rows")
    print(f"Strength: mean {summary['target']['mean_mpa']} MPa, "
          f"range {summary['target']['min_mpa']}-{summary['target']['max_mpa']} MPa")


if __name__ == "__main__":
    main()
