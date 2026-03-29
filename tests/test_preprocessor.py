"""
test_preprocessor.py

Unit and property-based tests for modules.preprocessor.
"""

import numpy as np
import pandas as pd
import pytest

from modules.preprocessor import clean, CRITICAL_COLUMNS


def _make_valid_df(**overrides):
    data = {
        'trans_date_trans_time': ['2019-01-01 00:00:18', '2019-01-02 12:30:00'],
        'amt': [10.5, 20.0],
        'is_fraud': [0, 1],
        'dob': ['1990-05-15', '1985-03-22'],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_returns_copy_not_same_object():
    df = _make_valid_df()
    result = clean(df)
    assert result is not df


def test_does_not_mutate_input():
    df = _make_valid_df()
    original_shape = df.shape
    original_dtypes = df.dtypes.copy()
    clean(df)
    assert df.shape == original_shape
    assert (df.dtypes == original_dtypes).all()


def test_drops_duplicate_rows():
    row = {
        'trans_date_trans_time': '2019-01-01 00:00:18',
        'amt': 10.5,
        'is_fraud': 0,
        'dob': '1990-05-15',
    }
    df = pd.DataFrame([row, row, row])
    result = clean(df)
    assert len(result) == 1


def test_raises_on_null_amt():
    df = _make_valid_df()
    df.loc[0, 'amt'] = np.nan
    with pytest.raises(ValueError):
        clean(df)


def test_raises_on_null_is_fraud():
    df = _make_valid_df()
    df.loc[0, 'is_fraud'] = np.nan
    with pytest.raises(ValueError):
        clean(df)


def test_raises_on_null_trans_date_trans_time():
    df = _make_valid_df()
    df.loc[0, 'trans_date_trans_time'] = None
    with pytest.raises(ValueError):
        clean(df)


def test_casts_trans_date_trans_time_to_datetime():
    df = _make_valid_df()
    result = clean(df)
    assert result['trans_date_trans_time'].dtype == 'datetime64[ns]'


def test_casts_dob_to_datetime():
    df = _make_valid_df()
    result = clean(df)
    assert result['dob'].dtype == 'datetime64[ns]'


def test_valid_df_no_row_loss_when_no_duplicates():
    df = _make_valid_df()
    result = clean(df)
    assert len(result) == len(df)
