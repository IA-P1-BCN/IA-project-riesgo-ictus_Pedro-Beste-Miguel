"""Contract tests: every shared interface imports and has the agreed signature.

These tests do not check behaviour; that belongs to each implementation task.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src import config, datos, evaluacion, modelos, paquete, preprocesado
from tests.datos_sinteticos import generar_df_sintetico


def _params(funcion) -> list[str]:
    return list(inspect.signature(funcion).parameters)


def test_columnas_coinciden_con_el_dataset():
    df = generar_df_sintetico()
    esperadas = set(preprocesado.COLUMNAS_NUMERICAS) | set(preprocesado.COLUMNAS_CATEGORICAS)
    assert esperadas | {preprocesado.TARGET} == set(df.columns)


def test_datos_sinteticos_tienen_forma_y_positivos():
    df = generar_df_sintetico(n=200, semilla=42)
    assert len(df) == 200
    assert df["stroke"].isin([0, 1]).all()
    assert df["stroke"].sum() >= 1
    assert df["bmi"].isna().any()


def test_datos_sinteticos_son_reproducibles():
    assert generar_df_sintetico(semilla=1).equals(generar_df_sintetico(semilla=1))


def test_firmas_preprocesado():
    assert _params(preprocesado.preprocesar) == ["df", "preprocesador"]
    assert _params(preprocesado.Preprocesador.ajustar) == ["self", "df"]
    assert _params(preprocesado.Preprocesador.transformar) == ["self", "df"]


def test_firma_dividir():
    assert _params(datos.dividir) == ["df", "semilla", "prop_val", "prop_test"]


def test_protocolo_modelo_exige_fit_y_predict_proba():
    class Falso:
        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.zeros(len(X))

    class SinPredict:
        def fit(self, X, y):
            return self

    assert isinstance(Falso(), modelos.ModeloRiesgo)
    assert not isinstance(SinPredict(), modelos.ModeloRiesgo)


def test_firmas_evaluacion():
    assert _params(evaluacion.evaluar) == ["y_true", "y_prob", "umbral"]
    assert _params(evaluacion.elegir_umbral) == ["y_true", "y_prob", "precision_minima"]


def test_firmas_paquete():
    assert _params(paquete.guardar_paquete) == ["directorio", "modelo", "preprocesador", "config"]
    assert _params(paquete.cargar_paquete) == ["directorio"]


def test_config_falla_sin_variables(monkeypatch, tmp_path):
    for nombre in ["DATA_PATH", "MODEL_DIR", "DATABASE_PATH", "MLFLOW_TRACKING_URI",
                   "MLFLOW_EXPERIMENT_NAME", "RANDOM_SEED"]:
        monkeypatch.delenv(nombre, raising=False)
    with pytest.raises(KeyError):
        config.cargar_config(env_file=tmp_path / "no_existe.env")


def test_config_lee_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_PATH", "data/stroke_dataset.csv")
    monkeypatch.setenv("MODEL_DIR", "modelos")
    monkeypatch.setenv("DATABASE_PATH", "data/predicciones.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "riesgo_ictus")
    monkeypatch.setenv("RANDOM_SEED", "42")
    cfg = config.cargar_config(env_file=tmp_path / "no_existe.env")
    assert cfg.random_seed == 42
    assert cfg.data_path.is_absolute()
    assert cfg.data_path.name == "stroke_dataset.csv"


@pytest.mark.parametrize(
    "llamada",
    [
        lambda: evaluacion.evaluar(np.array([0, 1]), np.array([0.1, 0.9])),
    ],
)
def test_stubs_pendientes_lanzan_not_implemented(llamada):
    with pytest.raises(NotImplementedError):
        llamada()


def test_preprocesado_reutiliza_estadisticas_y_esquema_de_train():
    train = generar_df_sintetico(n=3)
    train["bmi"] = [20.0, 40.0, np.nan]
    train["gender"] = "Female"
    X, fitted = preprocesado.preprocesar(train)
    assert X.shape[0] == len(train)
    assert np.isfinite(X).all()
    assert X[2, preprocesado.COLUMNAS_NUMERICAS.index("bmi")] == pytest.approx(0.0)

    patient = train.iloc[[2]].drop(columns=["stroke"]).assign(gender="Other", id=99)
    other_patient = patient.assign(bmi=120.0)
    alone, reused = preprocesado.preprocesar(patient, fitted)
    batch = fitted.transformar(pd.concat([patient, other_patient]))
    assert reused is fitted
    assert alone.shape == (1, X.shape[1])
    assert np.isfinite(batch).all()
    np.testing.assert_allclose(alone[0], batch[0])
    assert alone[0, preprocesado.COLUMNAS_NUMERICAS.index("bmi")] == pytest.approx(0.0)


def test_preprocesado_requiere_ajuste():
    with pytest.raises(RuntimeError):
        preprocesado.Preprocesador().transformar(generar_df_sintetico())


def test_dividir_estratifica_y_reserva_filas_reproducibles():
    df = generar_df_sintetico(n=500, prop_positivos=0.1)
    splits = datos.dividir(df, semilla=42, prop_val=0.15, prop_test=0.25)
    repeated = datos.dividir(df, semilla=42, prop_val=0.15, prop_test=0.25)
    assert [len(split) for split in splits] == [300, 75, 125]
    assert sorted(index for split in splits for index in split.index) == list(df.index)
    for split, same in zip(splits, repeated):
        assert split.equals(same)
        assert split["stroke"].mean() == pytest.approx(df["stroke"].mean(), abs=0.02)


@pytest.mark.parametrize(("prop_val", "prop_test"), [(0, 0.2), (0.5, 0.5), (0.2, float("nan"))])
def test_dividir_rechaza_proporciones_invalidas(prop_val, prop_test):
    with pytest.raises(ValueError):
        datos.dividir(generar_df_sintetico(), 42, prop_val, prop_test)
