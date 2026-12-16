"""Tests for the single test evaluation and the final report (E-13, #25)."""

from __future__ import annotations

import json

import pytest

from src import datos
from src.evaluacion import elegir_umbral, evaluar
from src.evaluacion_final import (
    aviso_precision_test,
    coeficientes_ordenados,
    generar_informe_final,
    main,
    marcar_valido_produccion,
    seccion_variables,
)
from src.modelos import RegresionLogisticaRiesgo
from src.paquete import cargar_paquete, guardar_paquete
from src.preprocesado import TARGET, preprocesar
from src.train import PROP_TEST, PROP_VAL
from tests.datos_sinteticos import generar_df_sintetico

SEMILLA = 42


@pytest.fixture
def df():
    return generar_df_sintetico(n=400, prop_positivos=0.2)


@pytest.fixture
def paquete(tmp_path, df):
    train, validacion, test = datos.dividir(
        df, semilla=SEMILLA, prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    X_train, preprocesador = preprocesar(train)
    modelo = RegresionLogisticaRiesgo(semilla=SEMILLA).fit(X_train, train[TARGET])
    umbral = elegir_umbral(
        validacion[TARGET].to_numpy(),
        modelo.predict_proba(preprocesador.transformar(validacion)),
        0.05,
    )
    directorio = tmp_path / "modelos"
    configuracion = {
        "modelo": "baseline",
        "semilla": SEMILLA,
        "umbral": umbral,
        "umbral_elegido": umbral,
        "precision_minima": 0.05,
        "particion_umbral": "validacion",
        "valido_produccion": False,
        "motivo_no_valido": "pendiente",
    }
    guardar_paquete(directorio, modelo, preprocesador, configuracion)
    return directorio, modelo, preprocesador, train, test, umbral


def _metricas(modelo, preprocesador, particion, umbral):
    probabilidades = modelo.predict_proba(preprocesador.transformar(particion))
    return evaluar(particion[TARGET].to_numpy(), probabilidades, umbral)


def test_coeficientes_ordenados_por_valor_absoluto(paquete):
    _, modelo, preprocesador, *_ = paquete

    pares = coeficientes_ordenados(modelo, preprocesador, top=5)

    assert len(pares) == 5
    valores = [abs(coeficiente) for _, coeficiente in pares]
    assert valores == sorted(valores, reverse=True)
    nombres = [nombre for nombre, _ in coeficientes_ordenados(modelo, preprocesador, top=50)]
    assert "age" in nombres


def test_coeficientes_incluye_variables_categoricas(paquete):
    _, modelo, preprocesador, *_ = paquete

    nombres = [nombre for nombre, _ in coeficientes_ordenados(modelo, preprocesador, top=50)]

    assert any(nombre.startswith("gender = ") for nombre in nombres)
    assert any(nombre.startswith("work_type = ") for nombre in nombres)


def test_coeficientes_solo_para_regresion_logistica(paquete):
    _, _, preprocesador, *_ = paquete

    with pytest.raises(ValueError, match="regresión logística"):
        coeficientes_ordenados(object(), preprocesador)


def test_seccion_variables_en_markdown():
    texto = seccion_variables([("age", 1.5), ("gender = Male", -0.25)])

    assert "**Variables más influyentes" in texto
    assert "| age | +1,500 |" in texto
    assert "| gender = Male | -0,250 |" in texto


def test_aviso_precision_test_bajo_minimo_con_intervalo():
    aviso = aviso_precision_test(
        {"test": {"precision": 0.1667}},
        {"test": {"precision": (0.111, 0.221)}},
        0.2,
    )

    assert "**Aviso de precisión en test.**" in aviso
    assert "0,167" in aviso
    assert "IC 95 % bootstrap [0,111; 0,221]" in aviso
    assert "mínimo del 20 %" in aviso
    assert "ADR-001, sección 5" in aviso
    assert "PR #64" in aviso
    assert "no se presenta como garantizada" in aviso


def test_aviso_precision_test_sin_intervalo():
    aviso = aviso_precision_test({"test": {"precision": 0.15}}, None, 0.2)

    assert "0,150" in aviso
    assert "IC" not in aviso


def test_aviso_precision_test_cumple_minimo_o_no_hay_test():
    assert aviso_precision_test({"test": {"precision": 0.2}}, None, 0.2) is None
    assert aviso_precision_test({"test": {"precision": 0.3}}, None, 0.2) is None
    assert aviso_precision_test({"train": {"precision": 0.1}}, None, 0.2) is None


def test_informe_final_incluye_aviso_si_precision_test_baja(paquete):
    _, modelo, preprocesador, train, test, umbral = paquete
    resultados = {
        "train": _metricas(modelo, preprocesador, train, umbral),
        "test": _metricas(modelo, preprocesador, test, umbral),
    }
    precision_test = resultados["test"]["precision"]

    texto = generar_informe_final(
        resultados,
        ic={"test": {"precision": (0.1, 0.2)}},
        precision_minima=precision_test + 0.1,
    )
    sin_aviso = generar_informe_final(resultados, precision_minima=0.0)

    assert "**Aviso de precisión en test.**" in texto
    assert "ADR-001, sección 5" in texto
    assert "Aviso de precisión" not in sin_aviso


def test_informe_final_incluye_test_y_variables(paquete):
    _, modelo, preprocesador, train, test, umbral = paquete
    resultados = {
        "train": _metricas(modelo, preprocesador, train, umbral),
        "test": _metricas(modelo, preprocesador, test, umbral),
    }

    texto = generar_informe_final(
        resultados, coeficientes=coeficientes_ordenados(modelo, preprocesador, top=3)
    )

    assert "| test |" in texto
    assert "Diferencia test - train" in texto
    assert "Variables más influyentes" in texto


def test_marcar_valido_produccion(paquete):
    directorio, modelo, preprocesador, _train, test, umbral = paquete
    metricas_test = _metricas(modelo, preprocesador, test, umbral)

    configuracion = marcar_valido_produccion(directorio, metricas_test)

    assert configuracion["valido_produccion"] is True
    assert "motivo_no_valido" not in configuracion
    assert configuracion["metricas_test"]["recall"] == pytest.approx(metricas_test["recall"])
    _, _, recargada = cargar_paquete(directorio)
    assert recargada["valido_produccion"] is True
    assert recargada["umbral"] == pytest.approx(umbral)


def test_marcar_valido_produccion_guarda_ic_test(paquete):
    directorio, modelo, preprocesador, _train, test, umbral = paquete
    ic_test = {"recall": (0.42, 0.70), "precision": (0.11, 0.22)}

    configuracion = marcar_valido_produccion(
        directorio,
        _metricas(modelo, preprocesador, test, umbral),
        ic_test=ic_test,
    )

    assert configuracion["ic_test"] == {
        "recall": [0.42, 0.70],
        "precision": [0.11, 0.22],
    }
    _, _, recargada = cargar_paquete(directorio)
    assert recargada["ic_test"]["precision"] == [
        pytest.approx(0.11),
        pytest.approx(0.22),
    ]


def test_marcar_valido_produccion_actualiza_la_decision(paquete):
    directorio, modelo, preprocesador, _train, test, umbral = paquete
    decision_path = directorio / "seleccion.json"
    decision_path.write_text(
        json.dumps({"ganador": "baseline", "valido_produccion": False}), encoding="utf-8"
    )

    configuracion = marcar_valido_produccion(
        directorio, _metricas(modelo, preprocesador, test, umbral)
    )

    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assert configuracion["valido_produccion"] is True
    assert decision["valido_produccion"] is True
    assert decision["ganador"] == "baseline"


def test_main_escribe_el_informe_y_marca_produccion(tmp_path, df, paquete, monkeypatch):
    directorio, *_ = paquete
    csv = tmp_path / "datos.csv"
    df.to_csv(csv, index=False)
    env = tmp_path / "test.env"
    env.write_text("# vacío: las variables se pasan por entorno\n", encoding="utf-8")
    monkeypatch.setenv("DATA_PATH", str(csv))
    monkeypatch.setenv("MODEL_DIR", str(directorio))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///unused.db")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "ictus_test")
    monkeypatch.setenv("RANDOM_SEED", str(SEMILLA))
    modelo, preprocesador, configuracion = cargar_paquete(directorio)
    configuracion["precision_minima"] = 0.99
    guardar_paquete(directorio, modelo, preprocesador, configuracion)
    salida = tmp_path / "informe.md"

    codigo = main(["--config", str(env), "--salida", str(salida), "--marcar-produccion"])

    assert codigo == 0
    texto = salida.read_text(encoding="utf-8")
    assert "| test |" in texto
    assert "Variables más influyentes" in texto
    assert "**Aviso de precisión en test.**" in texto
    assert "ADR-001, sección 5" in texto
    _, _, configuracion = cargar_paquete(directorio)
    assert configuracion["valido_produccion"] is True
    assert len(configuracion["ic_test"]["precision"]) == 2
    assert len(configuracion["ic_test"]["recall"]) == 2
