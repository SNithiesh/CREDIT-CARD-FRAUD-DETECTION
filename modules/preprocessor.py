"""
preprocessor.py

Cleans raw transaction DataFrames: drops duplicates, validates critical
columns for null values, and casts date/time columns to datetime64.
Does NOT mutate the input DataFrame.
"""

import pandas as pd


CRITICAL_COLUMNS = ['amt', 'is_fraud', 'trans_date_trans_time']


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a cleaned copy of the input DataFrame.

    Operations performed (in order):
    1. Copy the input so the original is never mutated.
    2. Drop duplicate rows.
    3. Raise ValueError if any nulls exist in critical columns.
    4. Cast ``trans_date_trans_time`` to datetime64.
    5. Cast ``dob`` to datetime64.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transaction DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned copy.

    Raises
    ------
    ValueError
        If critical columns contain null values.
    """
    copy = df.copy()
    copy = copy.drop_duplicates()

    null_mask = copy[CRITICAL_COLUMNS].isnull().any(axis=1)
    if null_mask.any():
        raise ValueError(
            f"Null values found in critical columns: {CRITICAL_COLUMNS}"
        )

    copy['trans_date_trans_time'] = pd.to_datetime(copy['trans_date_trans_time'])
    copy['dob'] = pd.to_datetime(copy['dob'])

    return copy
