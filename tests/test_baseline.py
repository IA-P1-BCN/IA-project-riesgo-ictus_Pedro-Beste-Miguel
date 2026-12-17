"""Tests for the logistic regression baseline, metrics and threshold selection (E-04)."""

from __future__ import annotations

import numpy as np
import pytest

from src import evaluacion, modelos
from src.train import entrenar_baseline
from tests.datos_sinteticos import generar_df_sintetico


def test_modelo_cumple_protocolo_y_devuelve_probabilidades():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] > 1).astype(int)
    y[0] = 1
    modelo = modelos.RegresionLogisticaRiesgo(semilla=42)
    assert isinstance(modelo, modelos.ModeloRiesgo)
    assert modelo.fit(X, y) is modelo
    prob = modelo.predict_proba(X)
    assert prob.shape == (100,)
    assert ((prob >= 0) & (prob <= 1)).all()


def test_modelo_usa_class_weight_balanced():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = np.zeros(50, dtype=int)
    y[:5] = 1
    modelo = modelos.RegresionLogisticaRiesgo(semilla=42).fit(X, y)
    assert modelo._modelo.class_weight == "balanced"


def test_evaluar_matriz_de_confusion_caso_conocido():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.8, 0.4, 0.1])
    m = evaluacion.evaluar(y_true, y_prob, umbral=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["umbral"] == 0.5


def test_elegir_umbral_maximiza_recall_con_precision_minima():
    # Sorted by score: 0.9 (P), 0.8 (N), 0.5 (P), 0.3 (N), 0.2 (N), 0.1 (N)
    y_true = np.array([1, 0, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.5, 0.3, 0.2, 0.1])
    # Threshold 0.9: precision 1.0, recall 0.5. Threshold 0.5: precision 0.67, recall 1.0.
    assert evaluacion.elegir_umbral(y_true, y_prob, precision_minima=0.6) == pytest.approx(0.5)
    assert evaluacion.elegir_umbral(y_true, y_prob, precision_minima=0.8) == pytest.approx(0.9)


def test_elegir_umbral_respeta_la_precision_del_umbral_elegido():
    rng = np.random.default_rng(1)
    y_true = (rng.random(400) < 0.2).astype(int)
    y_prob = np.clip(0.3 * y_true + rng.random(400) * 0.7, 0, 1)
    umbral = evaluacion.elegir_umbral(y_true, y_prob, precision_minima=0.4)
    assert evaluacion.evaluar(y_true, y_prob, umbral)["precision"] >= 0.4


def test_elegir_umbral_lanza_error_si_ningun_umbral_cumple():
    with pytest.raises(ValueError):
        evaluacion.elegir_umbral(np.array([0, 1]), np.array([0.9, 0.1]), precision_minima=0.6)


def test_elegir_umbral_rechaza_validacion_sin_positivos():
    with pytest.raises(ValueError):
        evaluacion.elegir_umbral(np.zeros(5, dtype=int), np.linspace(0, 1, 5), precision_minima=0.2)


def test_entrenar_baseline_devuelve_metricas_de_las_tres_particiones():
    # Prevalence 0.3 keeps the 20 % precision target reachable on synthetic data.
    df = generar_df_sintetico(n=600, semilla=7, prop_positivos=0.3)
    resultado = entrenar_baseline(df, semilla=42)
    assert 0 <= resultado["umbral"] <= 1
    for particion in ("train", "val", "test"):
        assert resultado[particion]["umbral"] == pytest.approx(resultado["umbral"])
    assert set(resultado["diferencias"]) == {"recall", "precision", "f1", "auc_roc"}


def test_intervalo_bootstrap_contiene_el_valor_puntual_en_caso_perfecto():
    y_true = np.array([1] * 20 + [0] * 80)
    y_prob = np.concatenate([np.full(20, 0.9), np.full(80, 0.1)])
    ic = evaluacion.intervalo_bootstrap(y_true, y_prob, umbral=0.5, n_iter=300)
    assert ic["recall"] == pytest.approx((1.0, 1.0))
    assert ic["precision"] == pytest.approx((1.0, 1.0))


def test_intervalo_bootstrap_es_reproducible_y_ordenado():
    rng = np.random.default_rng(3)
    y_true = (rng.random(200) < 0.2).astype(int)
    y_prob = np.clip(0.4 * y_true + rng.random(200) * 0.6, 0, 1)
    ic1 = evaluacion.intervalo_bootstrap(y_true, y_prob, 0.5, n_iter=300, semilla=42)
    ic2 = evaluacion.intervalo_bootstrap(y_true, y_prob, 0.5, n_iter=300, semilla=42)
    assert ic1 == ic2
    for bajo, alto in ic1.values():
        assert 0 <= bajo <= alto <= 1


def test_intervalo_bootstrap_rechaza_sin_positivos():
    with pytest.raises(ValueError):
        evaluacion.intervalo_bootstrap(np.zeros(5, dtype=int), np.linspace(0, 1, 5), 0.5)


@pytest.mark.parametrize("nivel", [0.0, 1.0, -0.1, 1.5])
def test_intervalo_bootstrap_rechaza_nivel_fuera_de_rango(nivel):
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])
    with pytest.raises(ValueError, match="nivel"):
        evaluacion.intervalo_bootstrap(y_true, y_prob, 0.5, nivel=nivel)


@pytest.mark.parametrize("n_iter", [0, -5])
def test_intervalo_bootstrap_rechaza_n_iter_no_positivo(n_iter):
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])
    with pytest.raises(ValueError, match="n_iter"):
        evaluacion.intervalo_bootstrap(y_true, y_prob, 0.5, n_iter=n_iter)


def test_diferencia_recall_es_cero_si_las_particiones_son_iguales():
    y = np.array([1] * 20 + [0] * 80)
    prob = np.concatenate([np.full(20, 0.9), np.full(80, 0.1)])
    punto, bajo, alto = evaluacion.intervalo_bootstrap_diferencia_recall(
        y, prob, y, prob, 0.5, n_iter=300
    )
    assert punto == pytest.approx(0.0)
    assert bajo <= 0.0 <= alto


def test_diferencia_recall_incluye_el_punto_y_es_reproducible():
    rng = np.random.default_rng(7)
    y_a = (rng.random(300) < 0.2).astype(int)
    prob_a = np.clip(0.5 * y_a + rng.random(300) * 0.5, 0, 1)
    y_b = (rng.random(120) < 0.2).astype(int)
    prob_b = np.clip(0.3 * y_b + rng.random(120) * 0.7, 0, 1)
    r1 = evaluacion.intervalo_bootstrap_diferencia_recall(y_a, prob_a, y_b, prob_b, 0.5, n_iter=300)
    r2 = evaluacion.intervalo_bootstrap_diferencia_recall(y_a, prob_a, y_b, prob_b, 0.5, n_iter=300)
    assert r1 == r2
    punto, bajo, alto = r1
    assert bajo <= punto <= alto


def test_diferencia_recall_rechaza_muestra_sin_positivos():
    y = np.array([1, 0, 1, 0])
    prob = np.array([0.9, 0.1, 0.8, 0.2])
    with pytest.raises(ValueError):
        evaluacion.intervalo_bootstrap_diferencia_recall(
            y, prob, np.zeros(4, dtype=int), prob, 0.5
        )


def test_diferencia_recall_valida_nivel_y_n_iter():
    y = np.array([1, 0, 1, 0])
    prob = np.array([0.9, 0.1, 0.8, 0.2])
    with pytest.raises(ValueError, match="nivel"):
        evaluacion.intervalo_bootstrap_diferencia_recall(y, prob, y, prob, 0.5, nivel=1.0)
    with pytest.raises(ValueError, match="n_iter"):
        evaluacion.intervalo_bootstrap_diferencia_recall(y, prob, y, prob, 0.5, n_iter=0)
