"""Split integrity and metric tests."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concrete_strength import data, modeling


@pytest.fixture(scope="module")
def clean_df():
    return data.clean()


def test_grouped_split_shares_no_mix(clean_df):
    train_idx, test_idx = modeling.split_indices(clean_df, "grouped")
    assert modeling.check_split_disjoint(clean_df, train_idx, test_idx) == 0


def test_random_split_does_share_mixes(clean_df):
    train_idx, test_idx = modeling.split_indices(clean_df, "random")
    overlap = set(clean_df.iloc[train_idx]["mix_id"]) & set(clean_df.iloc[test_idx]["mix_id"])
    assert len(overlap) > 0, "the row split is expected to leak mixes; that is the point of the comparison"


def test_splits_are_disjoint_and_cover_all_rows(clean_df):
    train_idx, test_idx = modeling.split_indices(clean_df, "grouped")
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(test_idx) == len(clean_df)


def test_metrics_on_perfect_predictions():
    y = np.array([10.0, 20.0, 30.0])
    m = modeling.regression_metrics(y, y)
    assert m["rmse_mpa"] == 0.0
    assert m["r2"] == 1.0
    assert m["mape_pct"] == 0.0
