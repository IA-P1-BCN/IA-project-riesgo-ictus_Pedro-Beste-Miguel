"""Model interface shared by the baseline, the Keras network and the tuning tasks."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.linear_model import LogisticRegression


@runtime_checkable
class ModeloRiesgo(Protocol):
    """Anything that can be trained and asked for stroke probabilities.

    Implementations: scikit-learn logistic regression (E-04) and the Keras
    wrapper (E-05). Both must return probabilities of the positive class (1).
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloRiesgo":
        """Train the model.

        Args:
            X: Feature matrix from ``preprocesar``.
            y: Binary target (``0`` or ``1``), shape ``(n,)``.

        Returns:
            The fitted model (``self``).
        """
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of the positive class.

        Args:
            X: Feature matrix from ``preprocesar``.

        Returns:
            Array of shape ``(n,)`` with values in ``[0, 1]``.
        """
        ...


class RegresionLogisticaRiesgo:
    """Baseline: logistic regression with ``class_weight='balanced'`` (ADR-001).

    The class weights are computed by scikit-learn from the labels received in
    ``fit``, so they only depend on the training split.
    """

    def __init__(self, semilla: int = 42, max_iter: int = 1000) -> None:
        """Create an unfitted model.

        Args:
            semilla: Random seed passed to scikit-learn for reproducibility.
            max_iter: Maximum number of solver iterations.
        """
        self._modelo = LogisticRegression(
            class_weight="balanced",
            random_state=semilla,
            max_iter=max_iter,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegresionLogisticaRiesgo":
        """Train the logistic regression on the training split.

        Args:
            X: Feature matrix from ``preprocesar`` (fitted on the same training split).
            y: Binary target (``0`` or ``1``), shape ``(n,)``.

        Returns:
            The fitted model (``self``).
        """
        self._modelo.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of the positive class (``stroke == 1``).

        Args:
            X: Feature matrix from ``preprocesar``.

        Returns:
            Array of shape ``(n,)`` with values in ``[0, 1]``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before ``fit``.
        """
        return self._modelo.predict_proba(X)[:, 1]
