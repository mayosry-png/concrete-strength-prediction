"""Feature engineering tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concrete_strength import config, features


def test_water_binder_ratio_math():
    df = pd.DataFrame([{
        "cement": 300.0, "blast_furnace_slag": 100.0, "fly_ash": 0.0, "water": 160.0,
        "superplasticizer": 5.0, "coarse_aggregate": 1000.0, "fine_aggregate": 700.0, "age": 28.0,
    }])
    out = features.add_engineered_features(df)
    assert out.loc[0, "total_binder"] == 400.0
    assert np.isclose(out.loc[0, "water_binder_ratio"], 0.4)
    assert np.isclose(out.loc[0, "water_cement_ratio"], 160.0 / 300.0)
    assert np.isclose(out.loc[0, "log_age"], np.log1p(28.0))


def test_zero_binder_does_not_explode():
    df = pd.DataFrame([{
        "cement": 0.0, "blast_furnace_slag": 0.0, "fly_ash": 0.0, "water": 150.0,
        "superplasticizer": 0.0, "coarse_aggregate": 1000.0, "fine_aggregate": 700.0, "age": 7.0,
    }])
    out = features.add_engineered_features(df)
    assert np.isfinite(out.loc[0, "water_binder_ratio"])
    assert np.isfinite(out.loc[0, "superplasticizer_per_binder"])


def test_feature_builder_output_shape():
    df = pd.DataFrame([{c: 1.0 for c in config.RAW_FEATURES}])
    builder = features.FeatureBuilder(features.ALL_FEATURES).fit(df)
    X = builder.transform(df)
    assert X.shape == (1, len(features.ALL_FEATURES))
    assert list(builder.get_feature_names_out()) == features.ALL_FEATURES


def test_engineered_features_do_not_change_row_count():
    df = pd.DataFrame([{c: 1.0 for c in config.RAW_FEATURES}] * 5)
    assert len(features.add_engineered_features(df)) == 5
