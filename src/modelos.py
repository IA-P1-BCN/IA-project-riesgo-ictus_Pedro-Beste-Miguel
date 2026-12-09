"""Model interface shared by the baseline, the Keras network and the tuning tasks."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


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
