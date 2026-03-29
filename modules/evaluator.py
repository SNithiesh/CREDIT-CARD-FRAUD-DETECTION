"""
evaluator.py

Computes evaluation metrics (Precision, Recall, F1, ROC-AUC) for each
fitted model, renders confusion matrices and ROC curves, and produces a
feature importance chart for the Random Forest.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def evaluate_model(name: str, model: BaseEstimator, X_test, y_test: pd.Series) -> dict:
    """
    Evaluate a single fitted model and return a metrics dictionary.

    Returns
    -------
    dict
        {'precision': float, 'recall': float, 'f1': float, 'roc_auc': float}
    """
    y_pred = model.predict(X_test)

    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except AttributeError:
        logger.warning("%s does not support predict_proba; falling back to decision_function.", name)
        y_proba = model.decision_function(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    weighted = report["weighted avg"]
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"\n{'='*50}\n  {name}\n{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    print(f"ROC-AUC: {roc_auc:.4f}")

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp.ax_.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.show()

    return {
        "precision": float(weighted["precision"]),
        "recall":    float(weighted["recall"]),
        "f1":        float(weighted["f1-score"]),
        "roc_auc":   float(roc_auc),
    }


def compare_models(results: dict) -> None:
    """Bar chart of ROC-AUC scores across all models."""
    names    = list(results.keys())
    roc_aucs = [results[n]["roc_auc"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, roc_aucs, color=["steelblue", "darkorange", "forestgreen"])
    for bar, val in zip(bars, roc_aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Model Comparison — ROC-AUC")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.show()


def plot_roc_curves(models: dict, X_tests: dict, y_test: pd.Series) -> None:
    """Overlaid ROC curves for all models on a single axes."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        X_test = X_tests[name]
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except AttributeError:
            y_proba = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model: RandomForestClassifier, feature_names: list) -> None:
    """Horizontal bar chart of Random Forest feature importances."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)  # ascending → bottom-to-top
    sorted_names = [feature_names[i] for i in indices]
    sorted_imp   = importances[indices]

    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.4)))
    ax.barh(sorted_names, sorted_imp, color="forestgreen")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance — Random Forest")
    plt.tight_layout()
    plt.show()
