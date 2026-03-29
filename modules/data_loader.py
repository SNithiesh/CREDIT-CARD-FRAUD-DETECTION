"""
data_loader.py

Loads raw CSV files (fraudTrain.csv / fraudTest.csv) and returns DataFrames
with basic integrity checks: file existence, required column presence, and
a summary of shapes and fraud rates.
"""

import os

import pandas as pd


REQUIRED_COLUMNS = [
    'trans_date_trans_time', 'cc_num', 'merchant', 'category', 'amt',
    'first', 'last', 'gender', 'street', 'city', 'state', 'zip',
    'lat', 'long', 'city_pop', 'job', 'dob', 'trans_num',
    'unix_time', 'merch_lat', 'merch_long', 'is_fraud',
]


def load_data(train_path: str, test_path: str) -> tuple:
    """
    Load training and test CSVs and return them as DataFrames.

    Parameters
    ----------
    train_path : str
        Path to the training CSV file.
    test_path : str
        Path to the test CSV file.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)

    Raises
    ------
    FileNotFoundError
        If either path does not point to an existing file.
    ValueError
        If required columns are missing from either DataFrame.
    """
    for label, path in [("train", train_path), ("test", test_path)]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find {label} file: '{path}'"
            )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    for label, df in [("train", train_df), ("test", test_df)]:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns in {label} data: {missing}"
            )

    for label, df in [("Train", train_df), ("Test", test_df)]:
        print(f"{label} shape: {df.shape} | fraud rate: {df['is_fraud'].mean():.4f}")

    return train_df, test_df
