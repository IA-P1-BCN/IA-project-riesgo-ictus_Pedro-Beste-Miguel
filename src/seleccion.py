"""Select the final model and freeze its threshold on validation (E-11, #22).

The rule is the one written in ``specs/evaluacion.md`` and fixed before looking
at the test split:

1. Keep the candidates whose validation precision, at their chosen threshold,
   is at least ``PRECISION_MINIMA`` (ADR-001).
2. Among them, keep the one with the highest validation recall.
3. Break ties by validation AUC-ROC, then by simplicity (``ORDEN_SIMPLICIDAD``).

The package of the winner is the one logged in its MLflow run (the exact fitted
model and preprocessor). Only the threshold is rewritten, and the validation
metrics are recomputed with it. Nothing is refitted. The test split is never read.
The package and the decision file are written to a staging directory, checked
against MLflow, and only then moved into ``MODEL_DIR``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import datos  # noqa: E402
from src.config import cargar_config  # noqa: E402
from src.evaluacion import elegir_umbral, evaluar  # noqa: E402
from src.paquete import PACKAGE_NAME, cargar_paquete, guardar_paquete  # noqa: E402
from src.preprocesado import TARGET  # noqa: E402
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
    "Umbral elegido en validación (#22) y congelado; falta ejecutar la evaluación final en test "
    "(python -m src.evaluacion_final --marcar-produccion)."
)
METRICAS_CLAVE = ("recall", "precision", "f1", "auc_roc")
TOLERANCIA = 1e-9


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


def leer_candidatos_mlflow(
    tracking_uri: str,
    experimento: str,
    experimento_ajuste: str,
    semilla: int,
) -> dict[str, dict[str, Any]]:
    """Read the validation metrics at the chosen threshold of the six candidates in MLflow.

    Only runs with the parameter ``semilla`` equal to ``semilla`` are considered. For
    each candidate the newest matching run is used. ``red_ajustada`` comes from the
    parent run of the tuning study (tag ``fase=ajuste_hiperparametros``).

    Returns:
        A dict ``{nombre: {"recall", "precision", "f1", "auc_roc", "umbral", "run_id"}}``
        with exactly the names in ``ORDEN_SIMPLICIDAD``.

    Raises:
        ValueError: If any of the six candidates has no complete run for ``semilla``.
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
            if run.data.params.get("semilla") != str(semilla):
                continue
            if run.data.tags.get("fase") == "ajuste_hiperparametros":
                nombre = "red_ajustada"
            elif nombre_experimento == experimento:
                nombre = run.data.params.get("modelo", "")
            else:
                continue
            if nombre not in ORDEN_SIMPLICIDAD:
                continue
            m = run.data.metrics
            if not all(f"{clave}_umbral_elegido" in m for clave in METRICAS_CLAVE):
                continue
            resultado[nombre] = {
                **{clave: m[f"{clave}_umbral_elegido"] for clave in METRICAS_CLAVE},
                "umbral": float(run.data.params["umbral_elegido"]),
                "run_id": run.info.run_id,
            }

    faltan = [nombre for nombre in ORDEN_SIMPLICIDAD if nombre not in resultado]
    if faltan:
        raise ValueError(
            f"Faltan candidatos con semilla {semilla} en MLflow: {', '.join(faltan)}"
        )
    return resultado


def preparar_paquete_del_run(
    tracking_uri: str,
    run_id: str,
    df: pd.DataFrame,
    semilla: int,
    directorio: Path,
    precision_minima: float = PRECISION_MINIMA,
) -> dict[str, Any]:
    """Load the package logged by a run, rewrite its threshold on validation and save it.

    The fitted model and preprocessor are the ones of the run; nothing is refitted.
    The split uses the same seed and proportions as the run, so the validation rows
    are the ones the run was evaluated on. The package is loaded from our own MLflow
    runs, which are a trusted source.

    Args:
        tracking_uri: MLflow tracking URI that holds the run.
        run_id: Run whose artifact ``modelo/paquete.zip`` is loaded.
        df: Full dataset including the ``stroke`` column.
        semilla: Seed used by the run for the split.
        directorio: Directory where the new ``paquete.zip`` is written.
        precision_minima: Minimum validation precision (ADR-001).

    Returns:
        A dict with ``umbral`` and ``metricas_validacion`` at that threshold.
    """
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    descarga = Path(
        client.download_artifacts(run_id, f"modelo/{PACKAGE_NAME}", str(directorio / "descarga"))
    )
    modelo, preprocesador, configuracion = cargar_paquete(descarga.parent)

    _train, validation, _reserved_test = datos.dividir(
        df, semilla=semilla, prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    X_validation = preprocesador.transformar(validation)
    y_validation = validation[TARGET].to_numpy()

    probabilidades = modelo.predict_proba(X_validation)
    umbral = elegir_umbral(y_validation, probabilidades, precision_minima)
    metricas = evaluar(y_validation, probabilidades, umbral)
    configuracion = {
        **configuracion,
        "run_id": run_id,
        "umbral": umbral,
        "umbral_elegido": umbral,
        "precision_minima": precision_minima,
        "particion_umbral": "validacion",
        "valido_produccion": False,
        "motivo_no_valido": MOTIVO_NO_VALIDO,
        "metricas_validacion": dict(metricas),
    }
    guardar_paquete(directorio, modelo, preprocesador, configuracion)
    return {"umbral": umbral, "metricas_validacion": metricas}


def verificar_contra_mlflow(paquete: Mapping[str, Any], esperado: Mapping[str, Any]) -> None:
    """Check that the rebuilt package reproduces the metrics and threshold logged in MLflow.

    Raises:
        ValueError: If a metric or the threshold differs by more than ``TOLERANCIA``.
    """
    for clave in METRICAS_CLAVE:
        if abs(paquete["metricas_validacion"][clave] - esperado[clave]) > TOLERANCIA:
            raise ValueError(f"La métrica {clave} del paquete no coincide con MLflow.")
    if abs(paquete["umbral"] - esperado["umbral"]) > TOLERANCIA:
        raise ValueError("El umbral reconstruido no coincide con el de MLflow.")


def publicar(directorio_temporal: Path, directorio: Path) -> None:
    """Move the staged package and decision file into ``directorio``.

    The package is moved first and the decision file last, so an interrupted move
    never leaves a decision that points to a package that was not written.
    """
    directorio.mkdir(parents=True, exist_ok=True)
    os.replace(directorio_temporal / PACKAGE_NAME, directorio / PACKAGE_NAME)
    os.replace(directorio_temporal / DECISION_FILE, directorio / DECISION_FILE)


def main(argv: list[str] | None = None) -> int:
    """Select the candidate, stage its package and check it, then publish it in ``MODEL_DIR``."""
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
            cfg.random_seed,
        )
        metricas = {nombre: {k: c[k] for k in METRICAS_CLAVE} for nombre, c in candidatos.items()}
        ganador = elegir_candidato(metricas)
        df = pd.read_csv(cfg.data_path)
        directorio = Path(cfg.model_dir)
        directorio.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".seleccion-", dir=directorio) as staging:
            temporal = Path(staging)
            paquete = preparar_paquete_del_run(
                cfg.mlflow_tracking_uri,
                candidatos[ganador]["run_id"],
                df,
                cfg.random_seed,
                temporal,
            )
            verificar_contra_mlflow(paquete, candidatos[ganador])
            decision = {
                "regla": (
                    "precision_validacion >= 0,20; mayor recall_validacion; "
                    "desempate por auc_roc_validacion y luego por simplicidad"
                ),
                "precision_minima": PRECISION_MINIMA,
                "semilla": cfg.random_seed,
                "ganador": ganador,
                "run_id_ganador": candidatos[ganador]["run_id"],
                "umbral_congelado": paquete["umbral"],
                "valido_produccion": False,
                "candidatos": candidatos,
            }
            (temporal / DECISION_FILE).write_text(
                json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            publicar(temporal, directorio)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"No se pudo completar la selección: {error}\n")

    esperado = candidatos[ganador]
    print(
        f"Ganador: {ganador} | umbral congelado: {paquete['umbral']:.4f} | "
        f"recall={esperado['recall']:.3f} precision={esperado['precision']:.3f} "
        f"auc_roc={esperado['auc_roc']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
