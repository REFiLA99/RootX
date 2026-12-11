"""
ROOTX – SmartFarm AI
Random Forest Compatibility Wrapper

Uses `sklearn.ensemble.RandomForestClassifier` when permitted by the OS/environment.
If Windows Application Control blocks `sklearn.ensemble` (specifically the
`_hist_gradient_boosting` Cython extension imported eagerly by `sklearn.ensemble`),
falls back transparently to a pure-Python ensemble of permitted
`sklearn.tree.DecisionTreeClassifier` estimators using bootstrap sampling and
random feature subsets (`max_features='sqrt'`), implementing the full scikit-learn
estimator interface (`fit`, `predict`, `predict_proba`, `feature_importances_`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier


class SklearnTreeRandomForestClassifier(BaseEstimator, ClassifierMixin):
    """Random Forest Classifier built from scikit-learn DecisionTreeClassifier estimators."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features: str | int | float | None = "sqrt",
        random_state: int | None = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SklearnTreeRandomForestClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X_arr.shape[1]

        rng = np.random.default_rng(self.random_state)
        n_samples = X_arr.shape[0]
        self.estimators_: list[DecisionTreeClassifier] = []
        importances = np.zeros(self.n_features_in_, dtype=np.float64)

        for i in range(self.n_estimators):
            sample_indices = rng.integers(0, n_samples, size=n_samples)
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeClassifier(
                criterion="gini",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=tree_seed,
            )
            tree.fit(X_arr[sample_indices], y_idx[sample_indices])
            self.estimators_.append(tree)
            importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        proba_sum = np.zeros((X_arr.shape[0], self.n_classes_), dtype=np.float64)
        for tree in self.estimators_:
            tree_proba = tree.predict_proba(X_arr)
            if tree_proba.shape[1] == self.n_classes_:
                proba_sum += tree_proba
            else:
                # Align columns in case a bootstrap sample missed a rare class
                for col_idx, cls_val in enumerate(tree.classes_):
                    proba_sum[:, int(cls_val)] += tree_proba[:, col_idx]
        return proba_sum / len(self.estimators_)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def get_random_forest_classifier(
    *,
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    random_state: int = 42,
) -> tuple[Any, str]:
    """Return (RandomForest instance, implementation label)."""
    try:
        from sklearn.ensemble import RandomForestClassifier

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,
        )
        return clf, "sklearn.ensemble.RandomForestClassifier"
    except ImportError:
        clf = SklearnTreeRandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            max_features="sqrt",
            random_state=random_state,
        )
        return clf, "SklearnTreeRandomForestClassifier (sklearn.tree ensemble)"
