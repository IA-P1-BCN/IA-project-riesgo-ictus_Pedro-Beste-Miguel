"""Input validation and helpers for the Streamlit app.

This module deliberately avoids importing Streamlit so the validation rules can
be unit-tested quickly. The allowed categories mirror the dataset, except for
``gender="Other"``, which the one-hot encoder treats as an all-zero category.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.preprocesado import COLUMNAS_CATEGORICAS, COLUMNAS_NUMERICAS

GENDER: tuple[str, ...] = ("Female", "Male", "Other")
YES_NO: tuple[str, ...] = ("No", "Yes")
WORK_TYPE: tuple[str, ...] = ("Govt_job", "Private", "Self-employed", "children")
RESIDENCE_TYPE: tuple[str, ...] = ("Rural", "Urban")
SMOKING_STATUS: tuple[str, ...] = (
    "formerly smoked",
    "never smoked",
    "smokes",
    "Unknown",
)

# Plausible clinical ranges for the prototype. The dataset has narrower bounds
# (age 0,08-82; glucose 55-272; BMI 14-49), but the app should not reject a
# patient just because they fall outside the training sample.
RANGOS: dict[str, tuple[float, float]] = {
    "age": (0.0, 120.0),
    "avg_glucose_level": (40.0, 400.0),
    "bmi": (10.0, 70.0),
}

CATEGORIAS: dict[str, tuple[str, ...]] = {
    "gender": GENDER,
    "ever_married": YES_NO,
    "work_type": WORK_TYPE,
    "Residence_type": RESIDENCE_TYPE,
    "smoking_status": SMOKING_STATUS,
}


def validar_paciente(datos: dict[str, Any]) -> list[str]:
    """Return the problems found in ``datos``; an empty list means valid.

    Args:
        datos: Patient values with the dataset column names, without ``stroke``.

    Returns:
        Human-readable error messages, one per invalid field.
    """
    errores: list[str] = []

    for columna, (minimo, maximo) in RANGOS.items():
        valor = datos.get(columna)
        if valor is None or isinstance(valor, bool) or not isinstance(valor, (int, float)):
            errores.append(f"{columna}: falta un valor numérico.")
        elif not np.isfinite(valor):
            errores.append(f"{columna}: el valor no es finito.")
        elif not minimo <= float(valor) <= maximo:
            errores.append(f"{columna}: debe estar entre {minimo:g} y {maximo:g}.")

    for columna, permitidas in CATEGORIAS.items():
        if datos.get(columna) not in permitidas:
            errores.append(f"{columna}: valor no válido ({datos.get(columna)!r}).")

    for columna in ("hypertension", "heart_disease"):
        if datos.get(columna) not in (0, 1):
            errores.append(f"{columna}: debe ser 0 o 1.")

    return errores


def construir_paciente(datos: dict[str, Any]) -> pd.DataFrame:
    """Return a one-row DataFrame with the columns expected by the preprocessor.

    Args:
        datos: Validated patient values keyed by dataset column name.

    Returns:
        DataFrame of shape ``(1, 10)`` without the target column.
    """
    columnas = list(COLUMNAS_NUMERICAS) + list(COLUMNAS_CATEGORICAS)
    return pd.DataFrame([{columna: datos[columna] for columna in columnas}])


def probabilidad_positiva(proba: np.ndarray) -> np.ndarray:
    """Return a 1-D array with the probability of the positive class.

    Accepts both the project interface (1-D) and scikit-learn's ``(n, 2)``
    output, so a package saved with either convention still works.

    Args:
        proba: Array of shape ``(n,)`` or ``(n, 2)``.

    Returns:
        Array of shape ``(n,)`` with values in ``[0, 1]``.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 2:
        proba = proba[:, 1]
    return proba.ravel()
