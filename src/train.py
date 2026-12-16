"""Train candidates for MLflow and produce the standalone baseline report."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

# Make ``src`` importable when this file is run as a script (``python src/train.py``).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402  (imports after sys.path setup)

from src import datos  # noqa: E402
from src.config import Config, cargar_config  # noqa: E402
from src.evaluacion import (  # noqa: E402
    Metricas,
    elegir_umbral,
    evaluar,
    intervalo_bootstrap,
    intervalo_bootstrap_diferencia_recall,
)
from src.modelos import ModeloRiesgo, RedDensa, RegresionLogisticaRiesgo  # noqa: E402
from src.paquete import guardar_paquete, registrar_run  # noqa: E402
from src.preprocesado import TARGET, preprocesar  # noqa: E402

PROP_VAL = 0.15
PROP_TEST = 0.20
PRECISION_MINIMA = 0.20  # ADR-001: minimum validation precision for the threshold
UMBRAL_DIFERENCIA = 0.05  # RF-06: train/test gap above 5 points is an alarm


def entrenar_baseline(
    df: pd.DataFrame,
    semilla: int,
    prop_val: float = PROP_VAL,
    prop_test: float = PROP_TEST,
    precision_minima: float = PRECISION_MINIMA,
) -> dict[str, Any]:
    """Train the baseline on ``df`` and return its metrics on train, validation and test.

    Args:
        df: Full dataset including the ``stroke`` column.
        semilla: Seed for the split and the model.
        prop_val: Fraction of the dataset reserved for validation.
        prop_test: Fraction of the dataset reserved for test.
        precision_minima: Minimum validation precision used to choose the threshold.

    Returns:
        A dict with ``umbral`` (float), ``train``, ``val`` and ``test`` (``Metricas``),
        and ``diferencias`` (test minus train for recall, precision, F1 and AUC-ROC).

    Raises:
        ValueError: If no threshold reaches ``precision_minima`` on validation.
    """
    train, val, test = datos.dividir(df, semilla=semilla, prop_val=prop_val, prop_test=prop_test)

    X_train, preprocesador = preprocesar(train)
    X_val, _ = preprocesar(val, preprocesador)
    X_test, _ = preprocesar(test, preprocesador)
    y_train = train[TARGET].to_numpy()
    y_val = val[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    modelo = RegresionLogisticaRiesgo(semilla=semilla).fit(X_train, y_train)

    # The threshold is chosen on validation only.
    umbral = elegir_umbral(y_val, modelo.predict_proba(X_val), precision_minima)

    metricas_train = evaluar(y_train, modelo.predict_proba(X_train), umbral)
    metricas_val = evaluar(y_val, modelo.predict_proba(X_val), umbral)
    # The test split is evaluated once, after the threshold is fixed.
    prob_train = modelo.predict_proba(X_train)
    prob_test = modelo.predict_proba(X_test)
    metricas_test = evaluar(y_test, prob_test, umbral)

    # Uncertainty (reporting only): test metrics, and the train-minus-test recall gap.
    punto, bajo, alto = intervalo_bootstrap_diferencia_recall(
        y_train, prob_train, y_test, prob_test, umbral, semilla=semilla
    )

    return {
        "umbral": umbral,
        "train": metricas_train,
        "val": metricas_val,
        "test": metricas_test,
        "diferencias": _diferencias(metricas_train, metricas_test),
        "ic_test": intervalo_bootstrap(y_test, prob_test, umbral, semilla=semilla),
        "brecha_recall_train_test": {"punto": punto, "ic": (bajo, alto)},
    }


def _diferencias(train: Metricas, test: Metricas) -> dict[str, float]:
    """Return test minus train for the key metrics (negative means test is worse)."""
    claves = ("recall", "precision", "f1", "auc_roc")
    return {clave: test[clave] - train[clave] for clave in claves}


def _imprimir_informe(resultado: dict[str, Any]) -> None:
    """Print the metrics and flag any train/test gap above ``UMBRAL_DIFERENCIA``."""
    print(f"Umbral elegido en validacion: {resultado['umbral']:.4f}")
    for particion in ("train", "val", "test"):
        m = resultado[particion]
        print(
            f"{particion:>5}: recall={m['recall']:.3f} precision={m['precision']:.3f} "
            f"f1={m['f1']:.3f} auc_roc={m['auc_roc']:.3f} accuracy={m['accuracy']:.3f} "
            f"| tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']}"
        )
    for clave, diferencia in resultado["diferencias"].items():
        alarma = " ALARMA: |diferencia| > 5 puntos" if abs(diferencia) > UMBRAL_DIFERENCIA else ""
        print(f"diferencia test-train {clave}: {diferencia:+.3f}{alarma}")
    for clave, (bajo, alto) in resultado["ic_test"].items():
        print(f"IC 95 % bootstrap test {clave}: [{bajo:.3f}, {alto:.3f}]")
    brecha = resultado["brecha_recall_train_test"]
    bajo, alto = brecha["ic"]
    print(
        f"brecha recall train-test: {brecha['punto']:+.3f} "
        f"IC 95 % bootstrap de la diferencia: [{bajo:+.3f}, {alto:+.3f}]"
    )


def _baseline_report(config_path: Path | None) -> None:
    """Load the configuration and the dataset, train the baseline and print the report."""
    cfg = cargar_config(config_path)
    df = pd.read_csv(cfg.data_path)
    resultado = entrenar_baseline(df, semilla=cfg.random_seed)
    _imprimir_informe(resultado)


ModelFactory = Callable[[int], ModeloRiesgo]
INITIAL_THRESHOLD = 0.5
METRICAS_UMBRAL_ELEGIDO = ("recall", "precision", "f1", "auc_roc")
# Candidate packages keep the fixed 0.5 threshold and are flagged as not valid for production.
# Only the final package in modelos/ is marked valid, after the single test evaluation (#25).
# The app shows this flag to the user.
VALIDO_PRODUCCION = False
MOTIVO_NO_VALIDO = (
    "Umbral fijo de 0,5 sin elegir ni congelar según ADR-001; candidato no válido para producción."
)


def entrenar(config: Config, model_name: str, factory: ModelFactory) -> str:
    """Fit on train and log validation results at the initial threshold."""
    data = pd.read_csv(config.data_path)
    train, validation, _reserved_test = datos.dividir(
        data, semilla=config.random_seed, prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    X_train, processor = preprocesar(train)
    X_validation = processor.transformar(validation)

    model = factory(config.random_seed)
    y_train = train[TARGET].to_numpy()
    y_validation = validation[TARGET].to_numpy()
    if isinstance(model, RedDensa):
        model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
    else:
        model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_validation)
    metrics = evaluar(y_validation, probabilities, umbral=INITIAL_THRESHOLD)
    # Threshold chosen on validation with the ADR-001 minimum precision. Logged next to the
    # fixed 0.5 run so runs can be filtered by the README rule without recomputing.
    umbral_elegido = elegir_umbral(y_validation, probabilities, PRECISION_MINIMA)
    metrics_elegido = evaluar(y_validation, probabilities, umbral=umbral_elegido)
    metrics_log = {
        **metrics,
        **{f"{name}_umbral_elegido": metrics_elegido[name] for name in METRICAS_UMBRAL_ELEGIDO},
    }
    params = {
        "modelo": model_name,
        "semilla": config.random_seed,
        "umbral": INITIAL_THRESHOLD,
        "particion": "validacion",
        "valido_produccion": VALIDO_PRODUCCION,
        "motivo_no_valido": MOTIVO_NO_VALIDO,
    }
    if isinstance(model, RedDensa):
        params.update({
            "hidden_units": model.hidden_units,
            "dropout": model.dropout,
            "l2": model.l2,
            "learning_rate": model.learning_rate,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
            "patience": model.patience,
            "class_weight": model.class_weight,
        })
    with TemporaryDirectory() as directory:
        package_dir = Path(directory)
        guardar_paquete(
            package_dir,
            model,
            processor,
            {**params, "metricas": metrics, "motivo_no_valido": MOTIVO_NO_VALIDO},
        )
        return registrar_run(
            config.mlflow_tracking_uri,
            config.mlflow_experiment_name,
            {**params, "umbral_elegido": umbral_elegido},  # chosen on validation, ADR-001
            metrics_log,
            package_dir,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Load an environment file and run the selected model factory."""
    parser = argparse.ArgumentParser(description="Entrena un candidato y lo registra en MLflow.")
    parser.add_argument("--modelo", help="baseline, keras o una fábrica como módulo:función.")
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuración: {args.config}")
    try:
        if args.modelo is None:
            _baseline_report(args.config)
            return 0
        if args.modelo == "baseline":
            factory = RegresionLogisticaRiesgo
        elif args.modelo == "keras":
            def factory(seed: int) -> ModeloRiesgo:
                return RedDensa(random_seed=seed)
        else:
            module_name, separator, factory_name = args.modelo.partition(":")
            if not separator or not module_name or not factory_name:
                parser.error("--modelo debe ser baseline, keras o módulo:función.")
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
