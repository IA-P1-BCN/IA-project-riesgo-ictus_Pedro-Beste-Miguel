"""End-to-end tests of the Streamlit app with the AppTest framework."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from src.paquete import guardar_paquete
from src.preprocesado import TARGET, preprocesar
from tests.datos_sinteticos import generar_df_sintetico

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402  (requires streamlit)

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def _guardar_paquete_de_prueba(directorio: Path) -> None:
    df = generar_df_sintetico(n=300, prop_positivos=0.2)
    X, preprocesador = preprocesar(df)
    modelo = LogisticRegression(max_iter=500, class_weight="balanced").fit(X, df[TARGET])
    guardar_paquete(directorio, modelo, preprocesador, {"umbral": 0.35, "modelo": "logistica"})


def test_app_muestra_la_prediccion_tras_enviar_el_formulario(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    _guardar_paquete_de_prueba(tmp_path)

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Estimación de riesgo de ictus"

    app.button[0].click().run()
    assert not app.exception
    assert app.error == []
    assert app.metric[0].label == "Probabilidad de ictus"
    assert app.metric[0].value.endswith("%")


def test_app_avisa_si_no_hay_paquete(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("No hay ningún paquete" in error.value for error in app.error)
