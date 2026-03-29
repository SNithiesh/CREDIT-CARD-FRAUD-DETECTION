"""
feature_engineer.py

Creates derived features, encodes categorical columns, scales numeric
features, and returns model-ready arrays.  Never mutates the input DataFrame.

Derived features added:
- ``hour``, ``day_of_week``, ``month``  — from ``trans_date_trans_time``
- ``age``                               — years between ``dob`` and transaction date
- ``geo_distance``                      — Euclidean distance between customer and merchant coords
- ``gender_enc``                        — binary encoding of ``gender`` (F=0, M=1)
- ``category_enc``                      — label-encoded ``category``
- ``state_enc``                         — label-encoded ``state``

PII / raw columns dropped before returning.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


# Columns to drop before returning the engineered DataFrame
DROP_COLUMNS = [
    'Unnamed: 0', 'trans_date_trans_time', 'cc_num', 'merchant',
    'first', 'last', 'gender', 'street', 'city', 'state', 'zip',
    'dob', 'trans_num', 'category', 'job',
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features, encode categoricals, and drop raw/PII columns.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame (output of ``preprocessor.clean``).

    Returns
    -------
    pd.DataFrame
        Transformed copy with engineered features and no PII columns.
    """
    out = df.copy()

    # Parse transaction datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(out['trans_date_trans_time']):
        out['trans_date_trans_time'] = pd.to_datetime(out['trans_date_trans_time'])

    # Temporal features
    out['hour'] = out['trans_date_trans_time'].dt.hour
    out['day_of_week'] = out['trans_date_trans_time'].dt.dayofweek
    out['month'] = out['trans_date_trans_time'].dt.month

    # Age in years
    if not pd.api.types.is_datetime64_any_dtype(out['dob']):
        out['dob'] = pd.to_datetime(out['dob'])
    out['age'] = out['trans_date_trans_time'].dt.year - out['dob'].dt.year

    # Geo distance (Euclidean)
    out['geo_distance'] = np.sqrt(
        (out['lat'] - out['merch_lat']) ** 2 +
        (out['long'] - out['merch_long']) ** 2
    )

    # Gender binary encoding: F=0, M=1
    out['gender_enc'] = (out['gender'].str.upper() == 'M').astype(int)

    # Label-encode category and state
    for col, enc_col in [('category', 'category_enc'), ('state', 'state_enc')]:
        le = LabelEncoder()
        le.fit(out[col].astype(str))
        classes = list(le.classes_)
        def _safe_transform(val, classes=classes):
            try:
                return classes.index(str(val))
            except ValueError:
                return -1
        out[enc_col] = out[col].astype(str).map(_safe_transform)

    # Drop PII / raw columns (only those present in the DataFrame)
    cols_to_drop = [c for c in DROP_COLUMNS if c in out.columns]
    # Also drop any stray unnamed/index columns (e.g. 'Column1', 'Unnamed: 1')
    cols_to_drop += [c for c in out.columns if c not in cols_to_drop and
                     (c.startswith('Unnamed:') or c.startswith('Column'))]
    out = out.drop(columns=cols_to_drop)

    return out


def get_X_y(df: pd.DataFrame) -> tuple:
    """
    Split an engineered DataFrame into features and target.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered DataFrame containing ``is_fraud``.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y) where X has no ``is_fraud`` column and y is ``is_fraud``.
    """
    return df.drop('is_fraud', axis=1), df['is_fraud']


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple:
    """
    Fit a StandardScaler on ``X_train`` and transform both splits.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    X_test : pd.DataFrame
        Test feature matrix.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, StandardScaler]
        (X_train_scaled, X_test_scaled, fitted_scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
