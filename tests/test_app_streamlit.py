"""End-to-end tests of the Streamlit app with the AppTest framework."""

from __future__ import annotations

from contextlib import closing
from dataclasses import fields
import json
from pathlib import Path
import sqlite3

import pytest
from sklearn.linear_model import LogisticRegression

from src.config import Config
from src.paquete import guardar_paquete
from src.preprocesado import TARGET, preprocesar
from tests.datos_sinteticos import generar_df_sintetico

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402  (requires streamlit)

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def _variables_de_ejemplo() -> dict[str, str]:
    """Read the defaults from ``.env.example`` (the tracked template)."""
    variables: dict[str, str] = {}
    for linea in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        nombre, valor = linea.split("=", 1)
        variables[nombre.strip()] = valor.strip()
    return variables


@pytest.fixture(autouse=True)
def variables_de_entorno(monkeypatch, tmp_path):
    """Define every variable that ``cargar_config`` needs.

    Values come from ``.env.example``, so the tests work on a clean checkout
    without a local ``.env``. If a new required variable is added to ``Config``
    and not to the template, the fixture fails with a clear message.
    """
    variables = _variables_de_ejemplo()
    requeridas = {campo.name.upper() for campo in fields(Config)}
    faltan = requeridas - variables.keys()
    assert not faltan, f"Faltan variables en .env.example: {sorted(faltan)}"
    for nombre, valor in variables.items():
        monkeypatch.setenv(nombre, valor)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "predicciones.db"))


def _guardar_paquete_de_prueba(
    directorio: Path,
    extra: dict | None = None,
    umbral: float | None = 0.35,
) -> None:
    df = generar_df_sintetico(n=300, prop_positivos=0.2)
    X, preprocesador = preprocesar(df)
    modelo = LogisticRegression(max_iter=500, class_weight="balanced").fit(X, df[TARGET])
    config = {"modelo": "logistica", **(extra or {})}
    if umbral is not None:
        config.setdefault("umbral", umbral)
    guardar_paquete(directorio, modelo, preprocesador, config)


def test_app_muestra_la_prediccion_tras_enviar_el_formulario(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    _guardar_paquete_de_prueba(tmp_path)

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Estimación de riesgo de ictus"
    db = tmp_path / "predicciones.db"
    assert not db.exists()

    app.button[0].click().run()
    assert not app.exception
    assert app.error == []
    assert app.metric[0].label == "Probabilidad de ictus"
    assert app.metric[0].value.endswith("%")

    app.run()
    with closing(sqlite3.connect(db)) as connection:
        (row,) = connection.execute(
            "SELECT entrada_json, prediccion, probabilidad FROM predicciones"
        ).fetchall()

    inputs, predicted, probability = row
    assert json.loads(inputs)["bmi"] == 28.0
    assert predicted == int(probability >= 0.35)
    assert app.exception == []


@pytest.mark.parametrize(
    ("extra", "debe_avisar"),
    [
        ({"valido_produccion": True}, False),
        ({"valido_produccion": False, "motivo_no_valido": "Motivo de prueba"}, True),
        ({}, True),  # paquete antiguo sin el campo
    ],
    ids=["valido", "no_valido", "campo_ausente"],
)
def test_app_avisa_segun_validez_del_paquete(tmp_path, monkeypatch, extra, debe_avisar):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    _guardar_paquete_de_prueba(tmp_path, extra)

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    avisos = [aviso.value for aviso in app.warning]
    hay_aviso = any("no validado para producción" in aviso for aviso in avisos)
    assert hay_aviso is debe_avisar
    if "motivo_no_valido" in extra:
        assert any("Motivo de prueba" in aviso for aviso in avisos)
    assert not any("Precisión en test" in info.value for info in app.info)


def test_app_muestra_precision_e_intervalo_de_test(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    _guardar_paquete_de_prueba(
        tmp_path,
        {
            "valido_produccion": True,
            "metricas_test": {"precision": 0.16666666666666666, "recall": 0.56},
            "ic_test": {"precision": [0.111, 0.221], "recall": [0.42, 0.698]},
            "precision_minima": 0.2,
        },
    )

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()

    assert not app.exception
    infos = [info.value for info in app.info]
    assert any("Precisión en test: 0,167" in info for info in infos)
    assert any("IC 95 % bootstrap [0,111; 0,221]" in info for info in infos)
    assert any("por debajo del mínimo del 20 %" in info for info in infos)
    assert any("ADR-001, sección 5" in info for info in infos)
    assert any("no se garantiza" in info for info in infos)


def test_app_muestra_precision_test_sin_intervalo_si_falta(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    _guardar_paquete_de_prueba(
        tmp_path,
        {
            "valido_produccion": True,
            "metricas_test": {"precision": 0.25},
            "precision_minima": 0.2,
        },
    )

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()

    assert not app.exception
    infos = [info.value for info in app.info]
    assert any("Precisión en test: 0,250" in info for info in infos)
    assert not any("por debajo" in info for info in infos)
    assert not any("IC 95 %" in info for info in infos)
    assert any("No se garantiza" in info for info in infos)


def test_app_avisa_si_no_hay_paquete(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("No hay ningún paquete" in error.value for error in app.error)


def test_app_avisa_si_el_paquete_esta_corrupto(tmp_path, monkeypatch):
    modelos = tmp_path / "modelos"
    modelos.mkdir()
    (modelos / "paquete.zip").write_bytes(b"no es un zip")
    monkeypatch.setenv("MODEL_DIR", str(modelos))

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()

    assert not app.exception
    assert any(
        "No hay ningún paquete de modelo válido" in error.value for error in app.error
    )


def test_app_usa_umbral_cero_cinco_si_el_paquete_no_lo_trae(tmp_path, monkeypatch):
    modelos = tmp_path / "modelos"
    monkeypatch.setenv("MODEL_DIR", str(modelos))
    _guardar_paquete_de_prueba(modelos, umbral=None)

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.button[0].click().run()

    assert not app.exception
    mensajes = [mensaje.value for mensaje in app.success]
    mensajes += [mensaje.value for mensaje in app.warning]
    assert any("umbral de decisión (0.50)" in mensaje for mensaje in mensajes)


def test_app_avisa_si_no_puede_guardar_la_prediccion(tmp_path, monkeypatch):
    modelos = tmp_path / "modelos"
    monkeypatch.setenv("MODEL_DIR", str(modelos))
    _guardar_paquete_de_prueba(modelos)
    bloqueado = tmp_path / "bloqueado"
    bloqueado.write_text("no es un directorio", encoding="utf-8")
    monkeypatch.setenv("DATABASE_PATH", str(bloqueado / "predicciones.db"))

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.button[0].click().run()

    assert not app.exception
    assert app.metric[0].label == "Probabilidad de ictus"
    assert any(
        "No se pudo guardar la predicción" in aviso.value for aviso in app.warning
    )
