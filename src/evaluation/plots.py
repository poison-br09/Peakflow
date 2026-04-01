"""Visualisation helpers for EDA and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import FIGURES_DIR

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_class_distribution(y: pd.Series, top_n: int = 25, save: bool = True):
    """Bar chart of the top-N most frequent account names."""
    counts = y.value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(12, 6))
    counts.plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Count")
    ax.set_title(f"Top {top_n} Account Name Categories")
    ax.invert_yaxis()
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    return fig


def plot_amount_distribution(df: pd.DataFrame, save: bool = True):
    """Histogram of log-transformed absolute amounts."""
    fig, ax = plt.subplots(figsize=(10, 5))
    log_amt = np.log1p(df["itemTotalAmount"].abs())
    ax.hist(log_amt, bins=60, color="steelblue", edgecolor="white")
    ax.set_xlabel("log(1 + |amount|)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Transaction Amounts (log-scale)")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "amount_distribution.png", dpi=150)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    top_n: int = 20,
    save: bool = True,
):
    """Plot confusion matrix for the top-N classes by support."""
    # Select top-N classes by row-sum (support)
    support = cm.sum(axis=1)
    top_idx = np.argsort(support)[::-1][:top_n]
    cm_sub = cm[np.ix_(top_idx, top_idx)]
    labels_sub = [labels[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm_sub,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_sub,
        yticklabels=labels_sub,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (Top {top_n} Classes)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    return fig


def plot_per_class_f1(summary_df: pd.DataFrame, top_n: int = 30, save: bool = True):
    """Horizontal bar chart of F1 scores for top-N classes."""
    sub = summary_df.head(top_n).sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#d9534f" if v < 0.85 else "steelblue" for v in sub["f1-score"]]
    ax.barh(sub["class"], sub["f1-score"], color=colors)
    ax.axvline(0.85, color="red", linestyle="--", linewidth=0.8, label="85% threshold")
    ax.set_xlabel("F1-Score")
    ax.set_title(f"Per-Class F1 Scores (Top {top_n} by Support)")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "per_class_f1.png", dpi=150)
    return fig
