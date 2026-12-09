"""Single preprocessing implementation shared by training, evaluation and the app.

The ``Preprocesador`` is fitted only on the training split. Once fitted, the
same object transforms validation, test and single patient records, so no
statistic from the evaluation data can leak into the model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

TARGET = "stroke"

COLUMNAS_NUMERICAS: tuple[str, ...] = (
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
)

COLUMNAS_CATEGORICAS: tuple[str, ...] = (
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
)


class Preprocesador:
    """Stateful transformer: imputation, encoding and scaling fitted on train only."""

    def ajustar(self, df: pd.DataFrame) -> "Preprocesador":
        """Learn imputation values, categories and scaling statistics from ``df``.

        Must be called only with the training split.

        Args:
            df: Training rows with the original dataset columns.

        Returns:
            The fitted instance (``self``).

        Raises:
            NotImplementedError: Until the implementation task (E-02) is merged.
        """
        raise NotImplementedError("E-02: implementar Preprocesador.ajustar")

    def transformar(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted transformation to ``df``.

        Args:
            df: Rows with the original input columns. The target column is ignored if present.

        Returns:
            Feature matrix ``X`` ready for a model, shape ``(len(df), n_features)``.

        Raises:
            NotImplementedError: Until E-02 is merged.
            RuntimeError: If called before ``ajustar`` (once implemented).
        """
        raise NotImplementedError("E-02: implementar Preprocesador.transformar")


def preprocesar(
    df: pd.DataFrame,
    preprocesador: Optional[Preprocesador] = None,
) -> tuple[np.ndarray, Preprocesador]:
    """Return the feature matrix ``X`` and the preprocessor used to build it.

    Args:
        df: Dataset rows.
        preprocesador: A fitted preprocessor to reuse (validation, test, app).
            If ``None``, a new one is fitted on ``df``, which must then be the
            training split.

    Returns:
        A tuple ``(X, preprocesador)``.

    Raises:
        NotImplementedError: Until E-02 is merged.
    """
    raise NotImplementedError("E-02: implementar preprocesar")
