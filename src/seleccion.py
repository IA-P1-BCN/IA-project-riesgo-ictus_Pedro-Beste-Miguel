"""Select the final model and freeze its threshold on validation (E-11, #22).

The rule is the one written in ``specs/evaluacion.md`` and fixed before looking
at the test split:

1. Keep the candidates whose validation precision, at their chosen threshold,
   is at least ``PRECISION_MINIMA`` (ADR-001).
2. Among them, keep the one with the highest validation recall.
3. Break ties by validation AUC-ROC, then by simplicity (``ORDEN_SIMPLICIDAD``).

The threshold of the winner is the one chosen on validation for that candidate
and is written into its package as ``umbral``. The test split is never read here.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import datos  # noqa: E402
from src.config import cargar_config  # noqa: E402
from src.evaluacion import elegir_umbral, evaluar  # noqa: E402
from src.modelos import ModeloRiesgo, RedDensa, RegresionLogisticaRiesgo  # noqa: E402
from src.paquete import guardar_paquete  # noqa: E402
from src.preprocesado import TARGET, preprocesar  # noqa: E402
from src.train import PRECISION_MINIMA, PROP_TEST, PROP_VAL  # noqa: E402

DECISION_FILE = "seleccion.json"
# Simplest first. Only used to break ties after recall and AUC-ROC.
ORDEN_SIMPLICIDAD: tuple[str, ...] = (
    "baseline",
    "src.experimentos:red_pequena",
    "red_ajustada",
    "keras",
    "src.experimentos:red_regularizada",
    "src.experimentos:red_sin_pesos",
)
MOTIVO_NO_VALIDO = (
    "Umbral elegido en validación (#22) y congelado; pendiente de la evaluación única "
    "en test (#25)."
)
METRICAS_CLAVE = ("recall", "precision", "f1", "auc_roc")


def elegir_candidato(
    metricas: Mapping[str, Mapping[str, float]],
    precision_minima: float = PRECISION_MINIMA,
    orden_simplicidad: Sequence[str] = ORDEN_SIMPLICIDAD,
) -> str:
    """Apply the selection rule to validation metrics and return the winner's name.

    Args:
        metricas: Validation metrics at each candidate's chosen threshold. Each
            value needs ``recall``, ``precision`` and ``auc_roc``.
        precision_minima: Minimum validation precision (ADR-001).
        orden_simplicidad: Candidate names from simplest to most complex, used as
            the last tie-break.

    Returns:
        The name of the selected candidate.

    Raises:
        ValueError: If no candidate reaches ``precision_minima`` or if a tie
            cannot be broken by ``orden_simplicidad``.
    """
    validos = [nombre for nombre, m in metricas.items() if m["precision"] >= precision_minima]
    if not validos:
        raise ValueError("Ningún candidato alcanza la precisión mínima de validación.")

    mejor_recall = max(metricas[nombre]["recall"] for nombre in validos)
    empatados = [nombre for nombre in validos if metricas[nombre]["recall"] == mejor_recall]

    mejor_auc = max(metricas[nombre]["auc_roc"] for nombre in empatados)
    empatados = [nombre for nombre in empatados if metricas[nombre]["auc_roc"] == mejor_auc]
    if len(empatados) == 1:
        return empatados[0]

    for nombre in orden_simplicidad:
        if nombre in empatados:
            return nombre
    raise ValueError(f"Empate sin resolver entre: {', '.join(empatados)}")


def construir_modelo(nombre: str, semilla: int) -> ModeloRiesgo:
    """Build the untrained model of a candidate from its name.

    ``red_ajustada`` is not rebuilt here: its configuration lives in the tuning
    run (``mejor_config.json``). Selecting it would need that configuration first.

    Raises:
        NotImplementedError: For candidates this module cannot rebuild.
        ValueError: For unknown names.
    """
    if nombre == "baseline":
        return RegresionLogisticaRiesgo(semilla=semilla)
    if nombre == "keras":
        return RedDensa(random_seed=semilla)
    if nombre.startswith("src.experimentos:"):
        from src import experimentos

        return getattr(experimentos, nombre.partition(":")[2])(semilla)
    if nombre == "red_ajustada":
        raise NotImplementedError(
            "red_ajustada no se reconstruye desde esta función: falta su configuración del ajuste."
        )
    raise ValueError(f"Candidato desconocido: {nombre}")


def construir_paquete(
    df: pd.DataFrame,
    semilla: int,
    nombre: str,
    directorio: Path,
    precision_minima: float = PRECISION_MINIMA,
) -> dict[str, Any]:
    """Refit a candidate on train, choose its threshold on validation and save its package.

    The fit and the threshold use the same split and seed as the MLflow run, so the
    validation metrics must match the ones logged for that candidate.

    Returns:
        A dict with ``umbral`` and the validation metrics at that threshold.
    """
    train, validation, _reserved_test = datos.dividir(
        df, semilla=semilla, prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    X_train, preprocesador = preprocesar(train)
    X_validation = preprocesador.transformar(validation)
    y_train = train[TARGET].to_numpy()
    y_validation = validation[TARGET].to_numpy()

    modelo = construir_modelo(nombre, semilla)
    modelo.fit(X_train, y_train)
    probabilidades = modelo.predict_proba(X_validation)

    umbral = elegir_umbral(y_validation, probabilidades, precision_minima)
    metricas = evaluar(y_validation, probabilidades, umbral)
    configuracion = {
        "modelo": nombre,
        "semilla": semilla,
        "umbral": umbral,
        "umbral_elegido": umbral,
        "precision_minima": precision_minima,
        "particion_umbral": "validacion",
        "valido_produccion": False,
        "motivo_no_valido": MOTIVO_NO_VALIDO,
        "metricas_validacion": dict(metricas),
    }
    directorio.mkdir(parents=True, exist_ok=True)
    guardar_paquete(directorio, modelo, preprocesador, configuracion)
    return {"umbral": umbral, "metricas_validacion": metricas}


def leer_candidatos_mlflow(
    tracking_uri: str,
    experimento: str,
    experimento_ajuste: str,
) -> dict[str, dict[str, float]]:
    """Read the validation metrics at the chosen threshold of every candidate in MLflow.

    The last run of each candidate name is used. ``red_ajustada`` comes from the
    parent run of the tuning study (tag ``fase=ajuste_hiperparametros``).

    Returns:
        A dict ``{nombre: {"recall", "precision", "f1", "auc_roc", "umbral", "run_id"}}``.
    """
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    resultado: dict[str, dict[str, Any]] = {}
    for nombre_experimento in (experimento, experimento_ajuste):
        experiment = client.get_experiment_by_name(nombre_experimento)
        if experiment is None:
            continue
        runs = sorted(
            client.search_runs([experiment.experiment_id], max_results=5000),
            key=lambda run: run.info.start_time,
        )
        for run in runs:
            if run.data.tags.get("mlflow.parentRunId"):
                continue
            if run.data.tags.get("fase") == "ajuste_hiperparametros":
                nombre = "red_ajustada"
            elif nombre_experimento == experimento:
                nombre = run.data.params.get("modelo", "")
            else:
                continue
            m = run.data.metrics
            if not all(f"{clave}_umbral_elegido" in m for clave in METRICAS_CLAVE):
                continue
            resultado[nombre] = {
                **{clave: m[f"{clave}_umbral_elegido"] for clave in METRICAS_CLAVE},
                "umbral": float(run.data.params["umbral_elegido"]),
                "run_id": run.info.run_id,
            }
    return resultado


def main(argv: list[str] | None = None) -> int:
    """Select the candidate, rebuild its package in ``MODEL_DIR`` and write the decision."""
    parser = argparse.ArgumentParser(
        description="Elige el modelo y congela su umbral en validación (#22)."
    )
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuración: {args.config}")
    try:
        cfg = cargar_config(args.config)
        candidatos = leer_candidatos_mlflow(
            cfg.mlflow_tracking_uri,
            cfg.mlflow_experiment_name,
            f"{cfg.mlflow_experiment_name}_tuning",
        )
        metricas = {nombre: {k: c[k] for k in METRICAS_CLAVE} for nombre, c in candidatos.items()}
        ganador = elegir_candidato(metricas)
        directorio = Path(cfg.model_dir)
        df = pd.read_csv(cfg.data_path)
        paquete = construir_paquete(df, cfg.random_seed, ganador, directorio)
    except (KeyError, ValueError, OSError, NotImplementedError) as error:
        parser.exit(1, f"No se pudo completar la selección: {error}\n")

    esperado = candidatos[ganador]
    for clave in METRICAS_CLAVE:
        if abs(paquete["metricas_validacion"][clave] - esperado[clave]) > 1e-9:
            parser.exit(1, f"La métrica {clave} del paquete no coincide con MLflow.\n")
    if abs(paquete["umbral"] - esperado["umbral"]) > 1e-9:
        parser.exit(1, "El umbral reconstruido no coincide con el de MLflow.\n")

    decision = {
        "regla": (
            "precision_validacion >= 0,20; mayor recall_validacion; "
            "desempate por auc_roc_validacion y luego por simplicidad"
        ),
        "precision_minima": PRECISION_MINIMA,
        "ganador": ganador,
        "umbral_congelado": paquete["umbral"],
        "valido_produccion": False,
        "candidatos": candidatos,
    }
    (directorio / DECISION_FILE).write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Ganador: {ganador} | umbral congelado: {paquete['umbral']:.4f} | "
        f"recall={esperado['recall']:.3f} precision={esperado['precision']:.3f} "
        f"auc_roc={esperado['auc_roc']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
