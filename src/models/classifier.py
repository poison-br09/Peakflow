"""Model training utilities."""

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import VotingClassifier

from src.config import RANDOM_SEED


def build_model() -> VotingClassifier:
    """Return a soft-voting ensemble of complementary linear classifiers.

    Components:
        - Logistic Regression (L2, C=5): strong baseline, well-calibrated probabilities.
        - Logistic Regression (L1, C=1): sparser feature selection, complementary view.
        - SGD with modified Huber loss: fast training, soft probability estimates.

    Note: ``class_weight`` is intentionally left at default (None) to maximise
    overall accuracy.  Balanced weights improve macro-F1 on rare classes but
    reduce overall accuracy due to over-predicting rare categories.
    """
    lr_l2 = LogisticRegression(
        C=5.0,
        penalty="l2",
        max_iter=2000,
        solver="saga",
        random_state=RANDOM_SEED,
    )

    lr_l1 = LogisticRegression(
        C=1.0,
        penalty="l1",
        max_iter=2000,
        solver="saga",
        random_state=RANDOM_SEED,
    )

    sgd = SGDClassifier(
        loss="modified_huber",
        alpha=1e-4,
        max_iter=2000,
        random_state=RANDOM_SEED,
    )

    ensemble = VotingClassifier(
        estimators=[("lr_l2", lr_l2), ("lr_l1", lr_l1), ("sgd", sgd)],
        voting="soft",
    )
    return ensemble


def build_single_lr() -> LogisticRegression:
    """Lightweight single model for fast experimentation."""
    return LogisticRegression(
        C=5.0,
        max_iter=2000,
        solver="saga",
        random_state=RANDOM_SEED,
    )
