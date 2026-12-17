"""Checks on the final package committed in ``modelos/`` (E-12, #23).

The package is the deliverable of the project: the selected model, its
preprocessor and the configuration with the threshold frozen on validation.
These tests pin its invariants so a later change cannot silently break it.
"""

import json
from pathlib import Path

import pytest

from src.datos import dividir
from src.evaluacion import evaluar
from src.modelos import ModeloRiesgo
from src.paquete import cargar_paquete
from src.preprocesado import TARGET
from src.seleccion import ORDEN_SIMPLICIDAD
from src.train import PROP_TEST, PROP_VAL

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "modelos"
DATA_PATH = ROOT / "data" / "stroke_dataset.csv"
TOLERANCIA = 1e-9
METRICAS_CLAVE = ("recall", "precision", "f1", "auc_roc", "tp", "fp", "fn", "tn")


@pytest.fixture(scope="module")
def configuracion() -> dict:
    """Return the configuration stored in the final package."""
    _modelo, _preprocesador, config = cargar_paquete(MODEL_DIR)
    return config


@pytest.fixture(scope="module")
def decision() -> dict:
    """Return the decision stored next to the final package."""
    return json.loads((MODEL_DIR / "seleccion.json").read_text(encoding="utf-8"))


def test_el_paquete_final_carga():
    modelo, preprocesador, configuracion = cargar_paquete(MODEL_DIR)
    assert isinstance(modelo, ModeloRiesgo)
    assert preprocesador is not None
    assert configuracion["modelo"] == "baseline"


def test_umbral_congelado_en_validacion(configuracion):
    assert configuracion["particion_umbral"] == "validacion"
    assert configuracion["umbral"] == configuracion["umbral_elegido"]
    assert configuracion["precision_minima"] == pytest.approx(0.2)


def test_evaluacion_en_test_completada(configuracion):
    assert configuracion["valido_produccion"] is True
    assert "motivo_no_valido" not in configuracion
    assert configuracion["particion_test"] == "test"
    metricas = configuracion["metricas_test"]
    for clave in METRICAS_CLAVE:
        assert clave in metricas
    assert metricas["umbral"] == pytest.approx(configuracion["umbral"])


def test_metricas_de_validacion_coherentes(configuracion):
    metricas = configuracion["metricas_validacion"]
    for clave in METRICAS_CLAVE:
        assert clave in metricas
    assert metricas["precision"] >= configuracion["precision_minima"]
    assert metricas["umbral"] == pytest.approx(configuracion["umbral"])
    total = metricas["tp"] + metricas["fp"] + metricas["fn"] + metricas["tn"]
    assert metricas["precision"] == pytest.approx(
        metricas["tp"] / (metricas["tp"] + metricas["fp"])
    )
    assert metricas["recall"] == pytest.approx(
        metricas["tp"] / (metricas["tp"] + metricas["fn"])
    )
    assert metricas["accuracy"] == pytest.approx((metricas["tp"] + metricas["tn"]) / total)


def test_la_decision_coincide_con_el_paquete(configuracion, decision):
    assert decision["ganador"] == configuracion["modelo"]
    assert decision["umbral_congelado"] == pytest.approx(configuracion["umbral"])
    assert decision["precision_minima"] == pytest.approx(configuracion["precision_minima"])
    assert decision["semilla"] == configuracion["semilla"]
    assert configuracion["run_id"] == decision["run_id_ganador"]
    assert decision["run_id_ganador"]
    assert decision["valido_produccion"] is True
    assert set(decision["candidatos"]) == set(ORDEN_SIMPLICIDAD)


@pytest.mark.skipif(not DATA_PATH.is_file(), reason="dataset local no disponible")
def test_reproduce_las_metricas_de_validacion(configuracion):
    import pandas as pd

    modelo, preprocesador, _ = cargar_paquete(MODEL_DIR)
    df = pd.read_csv(DATA_PATH)
    _train, validacion, _test = dividir(
        df, semilla=configuracion["semilla"], prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    probabilidades = modelo.predict_proba(preprocesador.transformar(validacion))
    metricas = evaluar(validacion[TARGET].to_numpy(), probabilidades, configuracion["umbral"])
    guardadas = configuracion["metricas_validacion"]
    for clave in METRICAS_CLAVE:
        assert metricas[clave] == pytest.approx(guardadas[clave], abs=TOLERANCIA)


@pytest.mark.skipif(not DATA_PATH.is_file(), reason="dataset local no disponible")
def test_reproduce_las_metricas_de_test(configuracion):
    import pandas as pd

    modelo, preprocesador, _ = cargar_paquete(MODEL_DIR)
    df = pd.read_csv(DATA_PATH)
    _train, _validacion, test = dividir(
        df, semilla=configuracion["semilla"], prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    probabilidades = modelo.predict_proba(preprocesador.transformar(test))
    metricas = evaluar(test[TARGET].to_numpy(), probabilidades, configuracion["umbral"])
    guardadas = configuracion["metricas_test"]
    for clave in METRICAS_CLAVE:
        assert metricas[clave] == pytest.approx(guardadas[clave], abs=TOLERANCIA)
