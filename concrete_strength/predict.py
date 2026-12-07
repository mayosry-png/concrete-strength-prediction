"""Predict compressive strength for one mix design from the command line.

Example:
    python -m concrete_strength.predict --cement 540 --water 162 --coarse 1040 \
        --fine 676 --age 28
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from . import config


def predict_mix(model, **kwargs) -> float:
    """model: fitted pipeline saved by scripts/02_train.py (takes raw mix columns)."""
    row = {c: 0.0 for c in config.RAW_FEATURES}
    row.update({k: float(v) for k, v in kwargs.items() if k in row})
    return float(model.predict(pd.DataFrame([row]))[0])


def main() -> None:
    p = argparse.ArgumentParser(description="Predict concrete compressive strength (MPa).")
    p.add_argument("--cement", type=float, required=True, help="kg/m3")
    p.add_argument("--blast-furnace-slag", dest="blast_furnace_slag", type=float, default=0.0, help="kg/m3")
    p.add_argument("--fly-ash", dest="fly_ash", type=float, default=0.0, help="kg/m3")
    p.add_argument("--water", type=float, required=True, help="kg/m3")
    p.add_argument("--superplasticizer", type=float, default=0.0, help="kg/m3")
    p.add_argument("--coarse", dest="coarse_aggregate", type=float, required=True, help="kg/m3")
    p.add_argument("--fine", dest="fine_aggregate", type=float, required=True, help="kg/m3")
    p.add_argument("--age", type=float, required=True, help="curing age in days")
    p.add_argument("--model", default=str(config.MODEL_FILE))
    args = p.parse_args()

    model = joblib.load(args.model)
    payload = {k: v for k, v in vars(args).items() if k != "model"}
    prediction = predict_mix(model, **payload)
    binder = args.cement + args.blast_furnace_slag + args.fly_ash
    print(
        f"Mix: cement {args.cement:g}, slag {args.blast_furnace_slag:g}, fly ash {args.fly_ash:g}, "
        f"water {args.water:g}, superplasticizer {args.superplasticizer:g}, "
        f"coarse {args.coarse_aggregate:g}, fine {args.fine_aggregate:g} kg/m3; "
        f"water/binder {args.water / max(binder, 1e-6):.3f}"
    )
    print(f"Predicted compressive strength at {args.age:g} days: {prediction:.1f} MPa")


if __name__ == "__main__":
    main()
