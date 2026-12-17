"""Single preprocessing implementation shared by training, evaluation and the app.

The ``Preprocesador`` is fitted only on the training split. Once fitted, the
same object transforms validation, test and single patient records, so no
statistic from the evaluation data can leak into the model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

    def __init__(self) -> None:
        self._transformer: ColumnTransformer | None = None

    def ajustar(self, df: pd.DataFrame) -> "Preprocesador":
        """Learn imputation values, categories and scaling statistics from ``df``.

        Must be called only with the training split.

        Args:
            df: Training rows with the original dataset columns.

        Returns:
            The fitted instance (``self``).
        """
        numeric = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
        )
        categorical = make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        transformer = ColumnTransformer(
            [
                ("numeric", numeric, list(COLUMNAS_NUMERICAS)),
                ("categorical", categorical, list(COLUMNAS_CATEGORICAS)),
            ]
        )
        self._transformer = transformer.fit(df)
        return self

    def transformar(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted transformation to ``df``.

        Args:
            df: Rows with the original input columns. The target column is ignored if present.

        Returns:
            Feature matrix ``X`` ready for a model, shape ``(len(df), n_features)``.

        Raises:
            RuntimeError: If called before ``ajustar``.
        """
        if self._transformer is None:
            raise RuntimeError("El preprocesador debe ajustarse antes de transformar.")
        return self._transformer.transform(df)

    def nombres_caracteristicas(self) -> list[str]:
        """Return the encoded feature names of the fitted transformer.

        Raises:
            RuntimeError: If called before ``ajustar``.
        """
        if self._transformer is None:
            raise RuntimeError("El preprocesador debe ajustarse antes de pedir los nombres.")
        return [str(nombre) for nombre in self._transformer.get_feature_names_out()]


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
    """
    if preprocesador is None:
        preprocesador = Preprocesador().ajustar(df)
    return preprocesador.transformar(df), preprocesador
