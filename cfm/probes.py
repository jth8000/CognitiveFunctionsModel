"""Linear probes: can a fact be read out of a representation by a weighted sum?

A probe is a logistic-regression classifier trained on *frozen* features. If it
scores well, the information is present and linearly accessible, so a small
adapter can use it easily. If it scores near chance, the information is either
absent or tangled up in a way a simple adapter will struggle with.

Used in M2 (is the information in DINOv2's features?) and M7 (what do the
learned latent messages actually carry?).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | dict[str, tuple[np.ndarray, np.ndarray]],
    y_test: np.ndarray | None = None,
    C: float = 1.0,
) -> dict:
    """Train a probe and score it.

    X_test/y_test: a single test set, or {name: (X, y)} for several.
    Returns accuracy per test set plus the majority-class baseline ("chance"):
    the accuracy of always guessing the most common training label.
    """
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    clf.fit(X_train, y_train)
    tests = X_test if isinstance(X_test, dict) else {"test": (X_test, y_test)}
    majority_label = Counter(y_train.tolist()).most_common(1)[0][0]
    out = {"n_train": len(y_train), "n_classes": len(set(y_train.tolist()))}
    for name, (X, y) in tests.items():
        out[f"{name}_acc"] = float(clf.score(X, y))
        out[f"{name}_chance"] = float(np.mean(y == majority_label))
        out[f"{name}_n"] = len(y)
    return out
