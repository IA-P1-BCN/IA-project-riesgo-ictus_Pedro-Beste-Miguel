"""Single evaluation of the frozen package on test and final report (E-13, #25).

The model and its threshold are loaded from ``MODEL_DIR``; nothing is refitted
and no hyperparameter or threshold is chosen here. The test split is read once
to report the final performance, as required by ``specs/evaluacion.md``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import datos  # noqa: E402
from src.config import cargar_config  # noqa: E402
from src.evaluacion import Metricas, evaluar, intervalo_bootstrap  # noqa: E402
from src.informe import generar_informe  # noqa: E402
from src.modelos import ModeloRiesgo, RegresionLogisticaRiesgo  # noqa: E402
from src.paquete import cargar_paquete, guardar_paquete  # noqa: E402
from src.preprocesado import (  # noqa: E402
    COLUMNAS_CATEGORICAS,
    COLUMNAS_NUMERICAS,
    TARGET,
    Preprocesador,
)
from src.train import PRECISION_MINIMA, PROP_TEST, PROP_VAL  # noqa: E402

INFORME_POR_DEFECTO = "informe.md"
VARIABLES_POR_DEFECTO = 10
DECISION_FILE = "seleccion.json"


def _nombre_visible(nombre: str) -> str:
    """Turn an encoded feature name into a readable one."""
    resto = nombre.split("__", 1)[-1]
    if resto in COLUMNAS_NUMERICAS:
        return resto
    for columna in sorted(COLUMNAS_CATEGORICAS, key=len, reverse=True):
        prefijo = f"{columna}_"
        if resto.startswith(prefijo):
            return f"{columna} = {resto[len(prefijo):]}"
    return resto


def coeficientes_ordenados(
    modelo: ModeloRiesgo,
    preprocesador: Preprocesador,
    top: int = VARIABLES_POR_DEFECTO,
) -> list[tuple[str, float]]:
    """Return ``top`` encoded features ordered by absolute coefficient.

    Only the logistic regression exposes coefficients. Numeric features are
    standardised, so their coefficient is per standard deviation; categorical
    ones are log-odds shifts relative to their reference category.

    Raises:
        ValueError: If the model is not the logistic regression or ``top`` <= 0.
    """
    if top <= 0:
        raise ValueError("top must be positive.")
    if not isinstance(modelo, RegresionLogisticaRiesgo):
        raise ValueError("Solo la regresión logística expone coeficientes.")
    nombres = preprocesador.nombres_caracteristicas()
    coeficientes = modelo.coeficientes()
    pares = [
        (_nombre_visible(nombre), float(coeficiente))
        for nombre, coeficiente in zip(nombres, coeficientes)
    ]
    pares.sort(key=lambda par: abs(par[1]), reverse=True)
    return pares[:top]


def seccion_variables(coeficientes: Sequence[tuple[str, float]]) -> str:
    """Render the influential-variables section as Markdown."""
    lineas = [
        "**Variables más influyentes (regresión logística).**",
        "",
        "Coeficientes ordenados por valor absoluto. Las variables numéricas están "
        "estandarizadas (efecto por desviación típica); las categóricas se comparan "
        "con su categoría de referencia.",
        "",
        "| Variable | Coeficiente |",
        "|---|---|",
    ]
    for nombre, coeficiente in coeficientes:
        valor = f"{coeficiente:+.3f}".replace(".", ",")
        lineas.append(f"| {nombre} | {valor} |")
    return "\n".join(lineas)


def _decimal(valor: float, digitos: int = 3) -> str:
    return f"{valor:.{digitos}f}".replace(".", ",")


def aviso_precision_test(
    resultados: Mapping[str, Metricas],
    ic: Mapping[str, Mapping[str, tuple[float, float]]] | None,
    precision_minima: float,
) -> str | None:
    """Return a Markdown warning if test precision is below the minimum.

    The warning reports the test precision, with its bootstrap interval when
    available, and states that the accepted limitation is documented in
    ADR-001, section 5. It is informative only: nothing is refitted or chosen.
    """
    metricas_test = resultados.get("test")
    if metricas_test is None:
        return None
    precision = float(metricas_test["precision"])
    if precision >= precision_minima:
        return None
    detalle = _decimal(precision)
    intervalo = (ic or {}).get("test", {}).get("precision")
    if intervalo is not None:
        bajo, alto = intervalo
        detalle += f"; IC 95 % bootstrap [{_decimal(bajo)}; {_decimal(alto)}]"
    minimo = f"{precision_minima * 100:g} %"
    return (
        f"**Aviso de precisión en test.** La precisión de test ({detalle}) queda "
        f"por debajo del mínimo del {minimo} fijado en ADR-001. Su aceptación está "
        "documentada en ADR-001, sección 5 (PR #64, review aprobatoria); no se "
        "presenta como garantizada."
    )


def generar_informe_final(
    resultados: Mapping[str, Metricas],
    *,
    coeficientes: Sequence[tuple[str, float]] | None = None,
    ic: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    precision_minima: float | None = None,
    titulo: str | None = "Informe de rendimiento del modelo final",
) -> str:
    """Render the metrics report, the precision warning and the variables."""
    texto = generar_informe(resultados, ic=ic, titulo=titulo)
    if precision_minima is not None:
        aviso = aviso_precision_test(resultados, ic, precision_minima)
        if aviso:
            texto = texto.rstrip("\n") + "\n\n" + aviso + "\n"
    if coeficientes:
        texto = texto.rstrip("\n") + "\n\n" + seccion_variables(coeficientes) + "\n"
    return texto


def marcar_valido_produccion(
    directorio: Path,
    metricas_test: Metricas,
    *,
    ic_test: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Mark the frozen package as valid for production and record the test metrics.

    The fitted model and preprocessor are kept; only the configuration changes.
    When given, the bootstrap intervals of the test metrics are stored as
    ``ic_test`` so the app can show the precision uncertainty. The selection
    record (``seleccion.json``) is updated too, so both artefacts agree on
    whether the model can go to production.
    """
    modelo, preprocesador, configuracion = cargar_paquete(directorio)
    configuracion = {
        **configuracion,
        "valido_produccion": True,
        "particion_test": "test",
        "metricas_test": dict(metricas_test),
    }
    if ic_test is not None:
        configuracion["ic_test"] = {
            metrica: [float(bajo), float(alto)]
            for metrica, (bajo, alto) in ic_test.items()
        }
    else:
        configuracion.pop("ic_test", None)
    configuracion.pop("motivo_no_valido", None)
    guardar_paquete(directorio, modelo, preprocesador, configuracion)
    decision_path = directorio / DECISION_FILE
    if decision_path.is_file():
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        decision["valido_produccion"] = True
        decision_path.write_text(
            json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return configuracion


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the frozen package on test, write the report and optionally mark it valid."""
    parser = argparse.ArgumentParser(
        description="Evalúa el paquete congelado en test y genera el informe (#25)."
    )
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / INFORME_POR_DEFECTO,
        help="Ruta del informe Markdown.",
    )
    parser.add_argument(
        "--marcar-produccion",
        action="store_true",
        help="Marca el paquete como válido para producción tras la evaluación.",
    )
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuración: {args.config}")
    try:
        cfg = cargar_config(args.config)
        directorio = Path(cfg.model_dir)
        modelo, preprocesador, configuracion = cargar_paquete(directorio)
        if configuracion.get("particion_umbral") != "validacion":
            raise ValueError("El umbral del paquete no se eligió en validación.")
        umbral = float(configuracion["umbral"])
        semilla = int(configuracion.get("semilla", cfg.random_seed))
        df = pd.read_csv(cfg.data_path)
        train, _validacion, test = datos.dividir(
            df, semilla=semilla, prop_val=PROP_VAL, prop_test=PROP_TEST
        )
        probabilidades_train = modelo.predict_proba(preprocesador.transformar(train))
        probabilidades_test = modelo.predict_proba(preprocesador.transformar(test))
        metricas_train = evaluar(train[TARGET].to_numpy(), probabilidades_train, umbral)
        metricas_test = evaluar(test[TARGET].to_numpy(), probabilidades_test, umbral)
        ic = intervalo_bootstrap(
            test[TARGET].to_numpy(), probabilidades_test, umbral, semilla=semilla
        )
        coeficientes = coeficientes_ordenados(modelo, preprocesador)
        precision_minima = float(
            configuracion.get("precision_minima", PRECISION_MINIMA)
        )
        texto = generar_informe_final(
            {"train": metricas_train, "test": metricas_test},
            coeficientes=coeficientes,
            ic={"test": ic},
            precision_minima=precision_minima,
        )
        salida = Path(args.salida)
        salida.parent.mkdir(parents=True, exist_ok=True)
        salida.write_text(texto, encoding="utf-8")
        if args.marcar_produccion:
            marcar_valido_produccion(directorio, metricas_test, ic_test=ic)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"No se pudo completar la evaluación final: {error}\n")

    print(f"Informe escrito en {salida}")
    print(f"Umbral congelado: {umbral:.4f}")
    print(
        f"test: recall={metricas_test['recall']:.3f} precision={metricas_test['precision']:.3f} "
        f"f1={metricas_test['f1']:.3f} auc_roc={metricas_test['auc_roc']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
