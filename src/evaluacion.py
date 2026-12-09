"""Metrics shared by every experiment, so runs are comparable in MLflow."""

from __future__ import annotations

from typing import TypedDict

import numpy as np


class Metricas(TypedDict):
    """Fixed set of metrics recorded for every run."""

    recall: float
    precision: float
    f1: float
    auc_roc: float
    accuracy: float  # reference only, never used to decide
    tn: int
    fp: int
    fn: int
    tp: int
    umbral: float


def evaluar(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral: float = 0.5,
) -> Metricas:
    """Compute the project metrics for the positive class (``stroke == 1``).

    Args:
        y_true: True labels, shape ``(n,)``.
        y_prob: Predicted probabilities of class 1, shape ``(n,)``.
        umbral: Decision threshold; ``y_prob >= umbral`` is predicted positive.

    Returns:
        A ``Metricas`` dict with recall, precision, F1, AUC-ROC, accuracy and the
        confusion matrix counts.

    Raises:
        NotImplementedError: Until E-14 / E-04 defines the implementation.
    """
    raise NotImplementedError("Implementar evaluar (ver issue de evaluacion)")


def elegir_umbral(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    precision_minima: float,
) -> float:
    """Pick the threshold that maximises recall subject to a minimum precision.

    Must be called with validation data only. Never with the test split.

    Args:
        y_true: Validation labels.
        y_prob: Validation probabilities of class 1.
        precision_minima: Minimum acceptable precision, in ``[0, 1]``.

    Returns:
        The chosen threshold in ``[0, 1]``.

    Raises:
        NotImplementedError: Until the selection task is merged.
        ValueError: If no threshold meets ``precision_minima``.
    """
    raise NotImplementedError("Implementar elegir_umbral (seleccion del modelo)")
