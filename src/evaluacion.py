"""Metrics shared by every experiment, so runs are comparable in MLflow."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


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
        ValueError: If ``y_true`` contains only one class (AUC-ROC is undefined).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return Metricas(
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_true, y_prob)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        umbral=float(umbral),
    )


def intervalo_bootstrap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral: float,
    n_iter: int = 2000,
    semilla: int = 42,
    nivel: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Bootstrap confidence intervals for recall and precision at a fixed threshold.

    Resamples rows with replacement. Resamples without positives are skipped for
    recall, and resamples without positive predictions are skipped for precision.
    Use it to report uncertainty, never to choose the threshold.

    Args:
        y_true: True labels, shape ``(n,)``.
        y_prob: Predicted probabilities of class 1, shape ``(n,)``.
        umbral: Decision threshold used for the predictions.
        n_iter: Number of bootstrap resamples.
        semilla: Seed for the resampling.
        nivel: Confidence level, in ``(0, 1)``.

    Returns:
        ``{"recall": (low, high), "precision": (low, high)}``.

    Raises:
        ValueError: If ``y_true`` has no positives or no interval can be estimated.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= umbral).astype(int)
    if y_true.sum() == 0:
        raise ValueError("y_true contains no positive cases.")

    rng = np.random.default_rng(semilla)
    n = len(y_true)
    recalls: list[float] = []
    precisiones: list[float] = []
    for _ in range(n_iter):
        indices = rng.integers(0, n, n)
        t = y_true[indices]
        p = y_pred[indices]
        tp = np.sum((t == 1) & (p == 1))
        if t.sum() > 0:
            recalls.append(tp / t.sum())
        if p.sum() > 0:
            precisiones.append(tp / p.sum())
    if not recalls or not precisiones:
        raise ValueError("Not enough resamples to estimate the intervals.")

    alpha = (1 - nivel) / 2
    low_high = [alpha, 1 - alpha]
    rec_low, rec_high = np.quantile(recalls, low_high)
    pre_low, pre_high = np.quantile(precisiones, low_high)
    return {
        "recall": (float(rec_low), float(rec_high)),
        "precision": (float(pre_low), float(pre_high)),
    }


def elegir_umbral(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    precision_minima: float,
) -> float:
    """Pick the threshold that maximises recall subject to a minimum precision.

    Must be called with validation data only. Never with the test split.
    If several thresholds give the same maximum recall, the highest one is
    chosen (fewer positive predictions).

    Args:
        y_true: Validation labels.
        y_prob: Validation probabilities of class 1.
        precision_minima: Minimum acceptable precision, in ``[0, 1]``.

    Returns:
        The chosen threshold in ``[0, 1]``.

    Raises:
        ValueError: If no threshold meets ``precision_minima``, or if
            ``y_true`` has no positive cases.
    """
    y_true = np.asarray(y_true)
    if not 0 <= precision_minima <= 1:
        raise ValueError("precision_minima must be in [0, 1].")
    if y_true.sum() == 0:
        raise ValueError("Validation labels contain no positive cases.")

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # The last precision/recall pair has no threshold; drop it to align arrays.
    precision, recall = precision[:-1], recall[:-1]

    valido = precision >= precision_minima
    if not valido.any():
        raise ValueError(
            f"No threshold reaches a validation precision of {precision_minima:.2f}."
        )

    recall_max = recall[valido].max()
    candidatos = np.flatnonzero(valido & (recall == recall_max))
    return float(thresholds[candidatos.max()])
