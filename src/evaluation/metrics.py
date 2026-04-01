"""Evaluation helpers: metrics computation and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    """Return a dictionary with overall and per-class metrics."""
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": acc,
        "report_dict": report,
        "report_text": classification_report(
            y_true, y_pred, labels=labels, zero_division=0
        ),
        "confusion_matrix": cm,
    }


def per_class_summary(report_dict: dict) -> pd.DataFrame:
    """Convert sklearn report dict to a sorted DataFrame (by support desc)."""
    rows = []
    for cls, vals in report_dict.items():
        if cls in ("accuracy", "macro avg", "weighted avg"):
            continue
        rows.append(
            {
                "class": cls,
                "precision": vals["precision"],
                "recall": vals["recall"],
                "f1-score": vals["f1-score"],
                "support": int(vals["support"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)
    return df
