"""Data loading and validation tests."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concrete_strength import config, data


@pytest.fixture(scope="module")
def clean_df():
    return data.clean()


def test_row_count_after_deduplication(clean_df):
    assert len(clean_df) == 1005
    assert clean_df.attrs["n_duplicates_removed"] == 25


def test_no_missing_values(clean_df):
    assert int(clean_df.isna().sum().sum()) == 0


def test_target_within_physical_range(clean_df):
    assert 2.0 < clean_df[config.TARGET].min() < 5.0
    assert 80.0 < clean_df[config.TARGET].max() < 85.0


def test_same_mix_keeps_one_id_across_ages(clean_df):
    grouped = clean_df.groupby("mix_id")[config.MIX_COMPONENTS].nunique()
    assert (grouped <= 1).all().all(), "a mix_id spans more than one mix design"


def test_validation_rejects_broken_data(clean_df):
    broken = clean_df.copy()
    broken.loc[0, "age"] = 5000
    with pytest.raises(ValueError, match="Data validation failed"):
        data.validate(broken)
