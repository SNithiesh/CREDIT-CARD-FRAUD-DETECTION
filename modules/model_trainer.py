"""
model_trainer.py

Instantiates and trains the three classifiers used in the fraud detection
pipeline: Logistic Regression, Decision Tree, and Random Forest.
All models use ``class_weight='balanced'`` to handle class imbalance.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def get_models() -> dict:
    """
    Return a dictionary of unfitted model instances.

    Returns
    -------
    dict[str, BaseEstimator]
        {
          'Logistic Regression': LogisticRegression(...),
          'Decision Tree':       DecisionTreeClassifier(...),
          'Random Forest':       RandomForestClassifier(...),
        }
    """
    return {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced', max_depth=10, random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            class_weight='balanced', n_estimators=100, max_depth=15,
            random_state=42, n_jobs=-1
        ),
    }


def train_all(
    models: dict,
    X_train_scaled: np.ndarray,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:
    """
    Fit each model on the appropriate input array.

    Logistic Regression is trained on ``X_train_scaled``; Decision Tree and
    Random Forest are trained on unscaled ``X_train``.

    Parameters
    ----------
    models : dict[str, BaseEstimator]
        Unfitted model instances (from ``get_models``).
    X_train_scaled : np.ndarray
        Scaled training features (for Logistic Regression).
    X_train : pd.DataFrame
        Unscaled training features (for tree-based models).
    y_train : pd.Series
        Training labels.

    Returns
    -------
    dict[str, BaseEstimator]
        Dictionary of fitted model instances.
    """
    fitted = {}
    for name, model in models.items():
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
