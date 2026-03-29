"""
eda.py

Generates exploratory visualizations on the training DataFrame.
All plots use matplotlib / seaborn and are independently callable.
``run_eda`` is the single entry point for the notebook.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Count plot of the ``is_fraud`` target column."""
    counts = df["is_fraud"].value_counts().sort_index()
    labels = {0: "Legitimate", 1: "Fraud"}

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [labels[i] for i in counts.index],
        counts.values,
        color=["steelblue", "tomato"],
    )
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.01,
            f"{int(bar.get_height()):,}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Class Distribution (is_fraud)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.show()


def plot_amount_by_class(df: pd.DataFrame) -> None:
    """Boxplot of transaction amount (``amt``) split by ``is_fraud``."""
    plot_df = df.copy()
    plot_df["amt_clipped"] = plot_df["amt"].clip(upper=500)

    plot_df["class_label"] = plot_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"})

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=plot_df,
        x="class_label",
        y="amt_clipped",
        hue="class_label",
        palette={"Legitimate": "steelblue", "Fraud": "tomato"},
        order=["Legitimate", "Fraud"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Transaction Amount by Class (clipped at $500)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Amount ($)")
    plt.tight_layout()
    plt.show()


def plot_fraud_by_category(df: pd.DataFrame) -> None:
    """Bar chart of fraud rate per merchant ``category``."""
    fraud_rate = (
        df.groupby("category")["is_fraud"]
        .mean()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    fraud_rate.plot(kind="barh", ax=ax, color="tomato")
    ax.set_title("Fraud Rate by Merchant Category")
    ax.set_xlabel("Fraud Rate")
    ax.set_ylabel("Category")
    plt.tight_layout()
    plt.show()


def plot_fraud_by_hour(df: pd.DataFrame) -> None:
    """Bar chart of fraud rate by hour extracted from ``trans_date_trans_time``."""
    plot_df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(plot_df["trans_date_trans_time"]):
        plot_df["trans_date_trans_time"] = pd.to_datetime(
            plot_df["trans_date_trans_time"]
        )
    plot_df["hour"] = plot_df["trans_date_trans_time"].dt.hour

    fraud_by_hour = plot_df.groupby("hour")["is_fraud"].mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    fraud_by_hour.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Fraud Rate by Hour of Day")
    ax.set_xlabel("Hour (0–23)")
    ax.set_ylabel("Fraud Rate")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.show()


def plot_fraud_by_gender(df: pd.DataFrame) -> None:
    """Bar chart of fraud rate by ``gender``."""
    fraud_by_gender = df.groupby("gender")["is_fraud"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    fraud_by_gender.plot(kind="bar", ax=ax, color=["steelblue", "tomato"])
    ax.set_title("Fraud Rate by Gender")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Fraud Rate")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.show()


def run_eda(df: pd.DataFrame) -> None:
    """Run all five EDA plot functions in sequence."""
    plot_class_distribution(df)
    plot_amount_by_class(df)
    plot_fraud_by_category(df)
    plot_fraud_by_hour(df)
    plot_fraud_by_gender(df)
