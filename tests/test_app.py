"""Tests for the app input validation and the prediction helpers."""

from __future__ import annotations

import numpy as np
import pytest

from app.validacion import (
    construir_paciente,
    probabilidad_positiva,
    validar_paciente,
)
from src.preprocesado import COLUMNAS_CATEGORICAS, COLUMNAS_NUMERICAS


def _paciente(**cambios: object) -> dict[str, object]:
    datos: dict[str, object] = {
        "gender": "Female",
        "age": 67.0,
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked",
    }
    datos.update(cambios)
    return datos


def test_paciente_valido_no_tiene_errores():
    assert validar_paciente(_paciente()) == []


def test_edad_fuera_de_rango():
    errores = validar_paciente(_paciente(age=130))
    assert any("age" in error for error in errores)


def test_valor_numerico_ausente_o_no_finito():
    assert any("bmi" in error for error in validar_paciente(_paciente(bmi=None)))
    assert any("bmi" in error for error in validar_paciente(_paciente(bmi=float("nan"))))


def test_categoria_no_valida():
    errores = validar_paciente(_paciente(gender="Femenino"))
    assert any("gender" in error for error in errores)


@pytest.mark.parametrize("campo", ["hypertension", "heart_disease"])
def test_binarias_solo_admiten_cero_o_uno(campo):
    errores = validar_paciente(_paciente(**{campo: 2}))
    assert any(campo in error for error in errores)


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("age", -0.1),
        ("avg_glucose_level", 39.9),
        ("avg_glucose_level", 400.1),
        ("bmi", 70.1),
        ("smoking_status", "fuma"),
        ("work_type", "Autónomo"),
        ("Residence_type", "Centro"),
        ("ever_married", "Tal vez"),
    ],
)
def test_rangos_y_categorias_invalidas(campo, valor):
    errores = validar_paciente(_paciente(**{campo: valor}))
    assert any(campo in error for error in errores)


def test_construir_paciente_usa_las_columnas_del_preprocesado():
    paciente = construir_paciente(_paciente())
    esperadas = list(COLUMNAS_NUMERICAS) + list(COLUMNAS_CATEGORICAS)
    assert paciente.shape == (1, len(esperadas))
    assert list(paciente.columns) == esperadas
    assert paciente.iloc[0]["smoking_status"] == "formerly smoked"


def test_probabilidad_positiva_acepta_una_o_dos_dimensiones():
    una_dimension = np.array([0.2, 0.8])
    dos_dimensiones = np.array([[0.8, 0.2], [0.1, 0.9]])
    np.testing.assert_allclose(probabilidad_positiva(una_dimension), una_dimension)
    np.testing.assert_allclose(probabilidad_positiva(dos_dimensiones), np.array([0.2, 0.9]))
