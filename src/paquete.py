"""Save, load and track model packages."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from src.evaluacion import Metricas
from src.modelos import ModeloRiesgo
from src.preprocesado import Preprocesador

PACKAGE_NAME = "paquete.zip"


def guardar_paquete(
    directorio: Path,
    modelo: ModeloRiesgo,
    preprocesador: Preprocesador,
    config: dict[str, Any],
) -> None:
    """Save a fitted model, preprocessor and JSON configuration as one archive."""
    configuration = json.dumps(config, allow_nan=False, ensure_ascii=False, indent=2)
    directorio.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directorio) as staging:
        archive_path = Path(staging) / PACKAGE_NAME
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("config.json", configuration)
            for name, value in (("modelo.pkl", modelo), ("preprocesador.pkl", preprocesador)):
                with archive.open(name, "w") as member:
                    pickle.dump(value, member, protocol=pickle.HIGHEST_PROTOCOL)
        archive_path.replace(directorio / PACKAGE_NAME)


def cargar_paquete(
    directorio: Path,
) -> tuple[ModeloRiesgo, Preprocesador, dict[str, Any]]:
    """Load a package from a trusted source; raise FileNotFoundError if incomplete."""
    path = directorio / PACKAGE_NAME
    with ZipFile(path) as archive:
        required = {"config.json", "modelo.pkl", "preprocesador.pkl"}
        missing = required.difference(archive.namelist())
        if missing:
            raise FileNotFoundError(f"Incomplete package {path}: {', '.join(sorted(missing))}")
        config = json.loads(archive.read("config.json"))
        with archive.open("modelo.pkl") as member:
            model = pickle.load(member)
        with archive.open("preprocesador.pkl") as member:
            preprocessor = pickle.load(member)
    return model, preprocessor, config


def registrar_run(
    tracking_uri: str,
    experiment_name: str,
    params: dict[str, Any],
    metricas: Metricas,
    directorio: Path,
) -> str:
    """Log parameters, evaluation metrics and a saved package to MLflow."""
    from mlflow import MlflowClient

    package_path = directorio / PACKAGE_NAME
    if not package_path.is_file():
        raise FileNotFoundError(package_path)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    )
    run_id = client.create_run(experiment_id).info.run_id
    try:
        for name, value in params.items():
            client.log_param(run_id, name, value)
        for name, value in metricas.items():
            client.log_metric(run_id, name, float(value))
        client.log_artifact(run_id, str(package_path), artifact_path="modelo")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id
