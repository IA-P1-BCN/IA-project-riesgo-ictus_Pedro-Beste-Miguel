"""Regression tests for the preprocessing and split contracts."""

import pickle

import numpy as np
import pytest

from src.datos import dividir
from src.preprocesado import TARGET, preprocesar
from tests.datos_sinteticos import generar_df_sintetico


def test_preprocesador_conserva_transformacion_al_recargar(tmp_path):
    df = generar_df_sintetico(n=100)
    train, val, _ = dividir(df, semilla=42)
    _, fitted = preprocesar(train)
    patient = val.iloc[[0]].drop(columns=TARGET).assign(bmi=np.nan)
    expected = fitted.transformar(patient)

    path = tmp_path / "preprocesador.pkl"
    path.write_bytes(pickle.dumps(fitted))
    restored = pickle.loads(path.read_bytes())

    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(restored.transformar(patient), expected)


def test_dividir_usa_proporciones_predeterminadas():
    df = generar_df_sintetico(n=100)
    df[TARGET] = [1] * 5 + [0] * 95

    train, val, test = dividir(df, semilla=42)

    assert [len(split) for split in (train, val, test)] == [60, 20, 20]
    assert [split[TARGET].sum() for split in (train, val, test)] == [3, 1, 1]


def test_dividir_rechaza_una_sola_fila_positiva():
    df = generar_df_sintetico(n=100, prop_positivos=0)

    with pytest.raises(ValueError, match="least populated class"):
        dividir(df, semilla=42)
