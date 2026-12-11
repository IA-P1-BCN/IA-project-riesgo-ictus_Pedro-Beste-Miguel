"""Smoke tests for the dense Keras network (E-05)."""

from __future__ import annotations

import numpy as np
import pytest

from src.modelos import RedDensa, calcular_class_weight, guardar_curvas_perdida
from src.preprocesado import preprocesar
from tests.datos_sinteticos import generar_df_sintetico


def test_calcular_class_weight_equilibra_las_clases():
    pesos = calcular_class_weight(np.array([0] * 90 + [1] * 10))
    assert pesos[0] == pytest.approx(100 / (2 * 90))
    assert pesos[1] == pytest.approx(5.0)


def test_calcular_class_weight_exige_dos_clases():
    with pytest.raises(ValueError):
        calcular_class_weight(np.zeros(10, dtype=int))


def test_red_densa_entrena_y_devuelve_probabilidades(tmp_path):
    df = generar_df_sintetico(n=240, prop_positivos=0.2)
    X, _ = preprocesar(df)
    y = df["stroke"].to_numpy()

    red = RedDensa(hidden_units=(16,), epochs=3, batch_size=32, patience=2, random_seed=7)
    red.fit(X, y)

    proba = red.predict_proba(X)
    assert proba.shape == (len(df),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert "loss" in red.history.history
    assert "val_loss" in red.history.history

    ruta = guardar_curvas_perdida(red.history, tmp_path / "curvas.png")
    assert ruta.exists()
    assert ruta.stat().st_size > 0


def test_red_densa_exige_entrenamiento():
    with pytest.raises(RuntimeError):
        RedDensa().predict_proba(np.zeros((1, 3)))
