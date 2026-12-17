"""Streamlit app: patient form, range validation and stroke prediction.

Run it from the repository root with::

    streamlit run app/streamlit_app.py

The app loads ``paquete.zip`` from ``MODEL_DIR`` (see ``.env``), asks for the
patient data, validates the ranges and returns the probability of stroke using
the threshold stored in the package.
"""

from __future__ import annotations

from collections.abc import Mapping
import sqlite3
import sys
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.persistencia import guardar_prediccion  # noqa: E402
from app.validacion import (  # noqa: E402  (import after sys.path setup)
    GENDER,
    RESIDENCE_TYPE,
    SMOKING_STATUS,
    WORK_TYPE,
    YES_NO,
    construir_paciente,
    probabilidad_positiva,
    validar_paciente,
)
from src.config import cargar_config  # noqa: E402
from src.informe import formatear_decimal  # noqa: E402
from src.paquete import cargar_paquete  # noqa: E402
from src.train import PRECISION_MINIMA  # noqa: E402


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo(directorio: str) -> tuple[Any, Any, dict[str, Any]]:
    """Load and cache the saved package (model, preprocessor, configuration)."""
    return cargar_paquete(Path(directorio))


def _mostrar_rendimiento_test(empaquetado: Mapping[str, Any]) -> None:
    """Show test precision with its bootstrap interval, when recorded.

    The result is an estimate, never a guarantee: ADR-001, section 5 accepts
    the limitation and requires showing the precision and its interval.
    Packages without ``metricas_test`` are left unchanged.
    """
    metricas_test = empaquetado.get("metricas_test")
    if not isinstance(metricas_test, Mapping) or "precision" not in metricas_test:
        return
    precision = float(metricas_test["precision"])
    texto = f"Precisión en test: {formatear_decimal(precision)}"
    ic_test = empaquetado.get("ic_test")
    intervalo = ic_test.get("precision") if isinstance(ic_test, Mapping) else None
    if isinstance(intervalo, (list, tuple)) and len(intervalo) == 2:
        bajo, alto = float(intervalo[0]), float(intervalo[1])
        texto += (
            f" (IC 95 % bootstrap [{formatear_decimal(bajo)}; "
            f"{formatear_decimal(alto)}])"
        )
    precision_minima = float(empaquetado.get("precision_minima", PRECISION_MINIMA))
    if precision < precision_minima:
        minimo = f"{precision_minima * 100:g} %"
        texto += (
            f". Queda por debajo del mínimo del {minimo}: su aceptación está "
            "documentada en ADR-001, sección 5, y no se garantiza este "
            "rendimiento en datos nuevos."
        )
    else:
        texto += ". No se garantiza este rendimiento en datos nuevos (ADR-001, sección 5)."
    st.info(texto)


def _preguntar_paciente() -> dict[str, Any]:
    """Render the form and return the raw patient values."""
    with st.form("paciente"):
        columna_izquierda, columna_derecha = st.columns(2)

        with columna_izquierda:
            gender = st.selectbox("Sexo", GENDER)
            age = st.number_input(
                "Edad (años)", min_value=0.0, max_value=120.0, value=50.0, step=1.0
            )
            hypertension = st.radio(
                "Hipertensión", YES_NO, horizontal=True, index=0
            )
            heart_disease = st.radio(
                "Cardiopatía", YES_NO, horizontal=True, index=0
            )
            ever_married = st.selectbox("Casado/a", YES_NO)

        with columna_derecha:
            work_type = st.selectbox("Tipo de trabajo", WORK_TYPE)
            residence_type = st.selectbox("Residencia", RESIDENCE_TYPE)
            avg_glucose_level = st.number_input(
                "Glucosa media (mg/dL)",
                min_value=40.0,
                max_value=400.0,
                value=100.0,
                step=1.0,
            )
            bmi = st.number_input(
                "IMC (kg/m²)", min_value=10.0, max_value=70.0, value=28.0, step=0.1
            )
            smoking_status = st.selectbox("Tabaquismo", SMOKING_STATUS)

        enviado = st.form_submit_button("Calcular probabilidad")

    if not enviado:
        return {}

    return {
        "gender": gender,
        "age": age,
        "hypertension": int(hypertension == "Yes"),
        "heart_disease": int(heart_disease == "Yes"),
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }


def main() -> None:
    """Render the app and, on submit, validate and predict."""
    st.set_page_config(page_title="Riesgo de ictus", page_icon="🩺", layout="centered")
    st.title("Estimación de riesgo de ictus")
    st.caption(
        "Prototipo docente: estima si el paciente ha tenido un ictus a partir de "
        "datos clínicos. No es un diagnóstico ni sustituye el criterio médico."
    )

    config = cargar_config()
    try:
        modelo, preprocesador, empaquetado = cargar_modelo(str(config.model_dir))
    except (FileNotFoundError, BadZipFile):
        st.error(
            f"No hay ningún paquete de modelo válido en `{config.model_dir}`. "
            "Ejecuta `python src/train.py` para generarlo."
        )
        st.stop()

    umbral = float(empaquetado.get("umbral", 0.5))
    if not empaquetado.get("valido_produccion", False):
        st.warning(
            "Modelo no validado para producción. "
            f"{empaquetado.get('motivo_no_valido', 'Sin trazabilidad de validación.')}"
        )
    _mostrar_rendimiento_test(empaquetado)

    datos = _preguntar_paciente()
    if not datos:
        return

    errores = validar_paciente(datos)
    if errores:
        for error in errores:
            st.error(error)
        return

    paciente = construir_paciente(datos)
    probabilidad = float(
        probabilidad_positiva(modelo.predict_proba(preprocesador.transformar(paciente)))[0]
    )

    prediccion = int(probabilidad >= umbral)
    try:
        guardar_prediccion(config.database_path, datos, prediccion, probabilidad)
    except (OSError, sqlite3.Error):
        st.warning("No se pudo guardar la predicción en la base de datos local.")

    st.metric("Probabilidad de ictus", f"{probabilidad:.1%}")
    st.progress(min(max(probabilidad, 0.0), 1.0))

    if prediccion:
        st.warning(
            f"Por encima del umbral de decisión ({umbral:.2f}): se recomienda "
            "valoración médica."
        )
    else:
        st.success(f"Por debajo del umbral de decisión ({umbral:.2f}).")

    with st.expander("Configuración del modelo"):
        st.json(empaquetado)


if __name__ == "__main__":
    main()
