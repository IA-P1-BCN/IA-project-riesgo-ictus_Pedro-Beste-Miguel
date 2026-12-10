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
        ValueError: If ``nivel`` is outside ``(0, 1)``, ``n_iter`` is not positive,
            ``y_true`` has no positives, or no interval can be estimated.
    """
    _validar_bootstrap(n_iter, nivel)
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


def intervalo_bootstrap_diferencia_recall(
    y_a: np.ndarray,
    prob_a: np.ndarray,
    y_b: np.ndarray,
    prob_b: np.ndarray,
    umbral: float,
    n_iter: int = 2000,
    semilla: int = 42,
    nivel: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap interval for ``recall(a) - recall(b)`` at a fixed threshold.

    Used for the train/test gap (RF-06): ``a`` is train and ``b`` is test. Each
    sample is resampled on its own, because the two splits are independent, so
    the uncertainty of both is included. Resamples without positives in either
    sample are skipped. Use it to report uncertainty, never to choose anything.

    Args:
        y_a: Labels of the first sample (e.g. train), shape ``(n_a,)``.
        prob_a: Probabilities of class 1 for ``y_a``.
        y_b: Labels of the second sample (e.g. test), shape ``(n_b,)``.
        prob_b: Probabilities of class 1 for ``y_b``.
        umbral: Decision threshold applied to both samples.
        n_iter: Number of bootstrap resamples.
        semilla: Seed for the resampling.
        nivel: Confidence level, in ``(0, 1)``.

    Returns:
        ``(punto, bajo, alto)``: the difference on the full samples and its
        percentile interval at ``nivel``.

    Raises:
        ValueError: If ``nivel`` is outside ``(0, 1)``, ``n_iter`` is not positive,
            either sample has no positives, or no resample is usable.
    """
    _validar_bootstrap(n_iter, nivel)
    ya = np.asarray(y_a).astype(int)
    pa = (np.asarray(prob_a) >= umbral).astype(int)
    yb = np.asarray(y_b).astype(int)
    pb = (np.asarray(prob_b) >= umbral).astype(int)
    if ya.sum() == 0 or yb.sum() == 0:
        raise ValueError("Both samples need positive cases to compare recall.")

    rng = np.random.default_rng(semilla)
    diferencias: list[float] = []
    for _ in range(n_iter):
        ia = rng.integers(0, len(ya), len(ya))
        ib = rng.integers(0, len(yb), len(yb))
        ra = _recall_o_none(ya[ia], pa[ia])
        rb = _recall_o_none(yb[ib], pb[ib])
        if ra is not None and rb is not None:
            diferencias.append(ra - rb)
    if not diferencias:
        raise ValueError("Not enough resamples to estimate the interval.")

    alpha = (1 - nivel) / 2
    bajo, alto = np.quantile(diferencias, [alpha, 1 - alpha])
    punto = _recall_o_none(ya, pa) - _recall_o_none(yb, pb)
    return float(punto), float(bajo), float(alto)


def _validar_bootstrap(n_iter: int, nivel: float) -> None:
    """Reject invalid bootstrap settings before resampling."""
    if not 0 < nivel < 1:
        raise ValueError("nivel must be in (0, 1).")
    if n_iter <= 0:
        raise ValueError("n_iter must be a positive integer.")


def _recall_o_none(y: np.ndarray, pred: np.ndarray) -> float | None:
    """Return recall for binary arrays, or ``None`` if there are no positives."""
    positivos = int(y.sum())
    if positivos == 0:
        return None
    return float(np.sum((y == 1) & (pred == 1)) / positivos)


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
