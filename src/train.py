"""Train a candidate, evaluate it on validation data and log the run."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.config import Config, cargar_config
from src.datos import dividir
from src.evaluacion import evaluar
from src.modelos import ModeloRiesgo
from src.paquete import guardar_paquete, registrar_run
from src.preprocesado import TARGET, preprocesar


ModelFactory = Callable[[int], ModeloRiesgo]
INITIAL_THRESHOLD = 0.5


def entrenar(config: Config, model_name: str, factory: ModelFactory) -> str:
    """Fit on train and log validation results at the initial threshold."""
    data = pd.read_csv(config.data_path)
    train, validation, _reserved_test = dividir(data, semilla=config.random_seed)
    X_train, processor = preprocesar(train)
    X_validation = processor.transformar(validation)

    model = factory(config.random_seed)
    model.fit(X_train, train[TARGET].to_numpy())
    probabilities = model.predict_proba(X_validation)
    metrics = evaluar(validation[TARGET].to_numpy(), probabilities, umbral=INITIAL_THRESHOLD)
    params = {
        "modelo": model_name,
        "semilla": config.random_seed,
        "umbral": INITIAL_THRESHOLD,
        "particion": "validacion",
    }
    with TemporaryDirectory() as directory:
        package_dir = Path(directory)
        guardar_paquete(package_dir, model, processor, {**params, "metricas": metrics})
        return registrar_run(
            config.mlflow_tracking_uri,
            config.mlflow_experiment_name,
            params,
            metrics,
            package_dir,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Load an environment file and run the selected model factory."""
    parser = argparse.ArgumentParser(description="Entrena un candidato y lo registra en MLflow.")
    parser.add_argument("--modelo", required=True, help="Fábrica del modelo como módulo:función.")
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    args = parser.parse_args(argv)
    module_name, separator, factory_name = args.modelo.partition(":")
    if not separator or not module_name or not factory_name:
        parser.error("--modelo debe tener el formato módulo:función.")
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuración: {args.config}")
    try:
        factory = getattr(import_module(module_name), factory_name)
        if not callable(factory):
            parser.error("--modelo debe indicar una fábrica invocable.")
        run_id = entrenar(cargar_config(args.config), args.modelo, factory)
    except (ImportError, AttributeError, KeyError, ValueError, OSError, NotImplementedError) as error:
        parser.exit(1, f"No se pudo completar el entrenamiento: {error}\n")
    print(f"Ejecución de MLflow: {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
