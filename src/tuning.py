"""Optuna hyperparameter search for the dense network (M-03), logged to MLflow.

The search runs on the training split only with stratified cross-validation, so
the validation split stays reserved for the final candidate evaluation and the
test split is never touched. Optuna's TPE sampler is seeded, every trial is
logged as a nested MLflow run, and the parent run stores the best configuration
and its model package.

The objective is the out-of-fold recall at the ADR-001 threshold (maximum recall
subject to a minimum precision) chosen on the pooled out-of-fold probabilities.
That threshold is chosen inside train, so it does not consume the validation
split. As in ``validar_cruzado``, choosing the threshold on the same
out-of-fold rows that are scored makes the objective slightly optimistic; it is
used to rank configurations, not to report the final performance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# Make ``src`` importable when this file is run as a script (``python src/tuning.py``).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import datos  # noqa: E402  (imports after sys.path setup)
from src.config import cargar_config  # noqa: E402
from src.evaluacion import elegir_umbral, evaluar  # noqa: E402
from src.modelos import RedDensa  # noqa: E402
from src.paquete import guardar_paquete  # noqa: E402
from src.preprocesado import TARGET, preprocesar  # noqa: E402
from src.train import (  # noqa: E402
    MOTIVO_NO_VALIDO,
    PRECISION_MINIMA,
    PROP_TEST,
    PROP_VAL,
)

N_TRIALS = 20
N_SPLITS = 3
EPOCHS = 100
PATIENCE = 10

DROPOUT_MIN = 0.0
DROPOUT_MAX = 0.6
L2_MIN = 1e-6
L2_MAX = 1e-2
LR_MIN = 1e-4
LR_MAX = 1e-2
BATCH_SIZES = (16, 32, 64)

# Fixed architectures keep the search readable and comparable between trials.
ARQUITECTURAS: dict[str, tuple[int, ...]] = {
    "32": (32,),
    "64": (64,),
    "64-32": (64, 32),
    "128-64": (128, 64),
    "128-64-32": (128, 64, 32),
}

TUNING_EXPERIMENT_SUFFIX = "_tuning"
METRICAS_UMBRAL_ELEGIDO = ("recall", "precision", "f1", "auc_roc")


def sugerir_parametros(trial: Any) -> dict[str, Any]:
    """Suggest one dense-network configuration from an Optuna trial.

    Args:
        trial: Optuna trial used to sample the search space.

    Returns:
        A dict with ``arquitectura`` (its readable name), ``hidden_units``, and
        the sampled ``dropout``, ``l2``, ``learning_rate`` and ``batch_size``.
    """
    arquitectura = trial.suggest_categorical("arquitectura", list(ARQUITECTURAS))
    return {
        "arquitectura": arquitectura,
        "hidden_units": ARQUITECTURAS[arquitectura],
        "dropout": trial.suggest_float("dropout", DROPOUT_MIN, DROPOUT_MAX, step=0.1),
        "l2": trial.suggest_float("l2", L2_MIN, L2_MAX, log=True),
        "learning_rate": trial.suggest_float("learning_rate", LR_MIN, LR_MAX, log=True),
        "batch_size": trial.suggest_categorical("batch_size", list(BATCH_SIZES)),
    }


def _parametros_mlflow(params: dict[str, Any]) -> dict[str, Any]:
    """Return the trial configuration with values that MLflow can log as params."""
    return {
        "arquitectura": params["arquitectura"],
        "hidden_units": "-".join(str(units) for units in params["hidden_units"]),
        "dropout": float(params["dropout"]),
        "l2": float(params["l2"]),
        "learning_rate": float(params["learning_rate"]),
        "batch_size": int(params["batch_size"]),
    }


def _preparar_pliegues(
    desarrollo: pd.DataFrame,
    semilla: int,
    n_splits: int,
) -> list[dict[str, Any]]:
    """Fit the preprocessor and return the X/y arrays of every stratified fold.

    The preprocessor is fitted only on each fold's training rows, so the
    validation rows of the fold never leak into the transformation. Doing this
    once, before the Optuna study, avoids repeating it for every trial.
    """
    y = desarrollo[TARGET].to_numpy()
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    pliegues: list[dict[str, Any]] = []
    for indices_train, indices_val in folds.split(desarrollo, y):
        fold_train = desarrollo.iloc[indices_train]
        fold_val = desarrollo.iloc[indices_val]
        X_train, processor = preprocesar(fold_train)
        pliegues.append(
            {
                "X_train": X_train,
                "y_train": fold_train[TARGET].to_numpy(),
                "X_val": processor.transformar(fold_val),
                "y_val": fold_val[TARGET].to_numpy(),
                "indices_val": indices_val,
            }
        )
    return pliegues


def _evaluar_pliegues(
    pliegues: list[dict[str, Any]],
    params: dict[str, Any],
    semilla: int,
    epochs: int,
    precision_minima: float,
) -> dict[str, Any]:
    """Train one configuration on every fold and score its pooled out-of-fold metrics.

    Returns:
        A dict with the pooled out-of-fold metrics (``recall``, ``precision``,
        ``f1``, ``auc_roc``, ``umbral``, confusion counts), the mean fold AUC,
        and ``factible``. When no threshold reaches ``precision_minima``,
        ``factible`` is ``False`` and the recall/f1 scores are zero; AUC is still
        reported because it does not depend on the threshold.
    """
    y_oof = np.empty(sum(len(pliegue["y_val"]) for pliegue in pliegues), dtype=int)
    p_oof = np.empty(len(y_oof), dtype=float)
    auc_pliegues: list[float] = []

    for pliegue in pliegues:
        model = RedDensa(
            hidden_units=params["hidden_units"],
            dropout=params["dropout"],
            l2=params["l2"],
            learning_rate=params["learning_rate"],
            epochs=epochs,
            batch_size=params["batch_size"],
            patience=PATIENCE,
            class_weight="balanced",
            random_seed=semilla,
        )
        model.fit(
            pliegue["X_train"],
            pliegue["y_train"],
            X_val=pliegue["X_val"],
            y_val=pliegue["y_val"],
        )
        probabilities = model.predict_proba(pliegue["X_val"])
        y_oof[pliegue["indices_val"]] = pliegue["y_val"]
        p_oof[pliegue["indices_val"]] = probabilities
        auc_pliegues.append(evaluar(pliegue["y_val"], probabilities, 0.5)["auc_roc"])

    auc_oof = evaluar(y_oof, p_oof, 0.5)["auc_roc"]
    try:
        umbral = elegir_umbral(y_oof, p_oof, precision_minima)
    except ValueError as error:
        return {
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "auc_roc": auc_oof,
            "accuracy": 0.0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "umbral": 0.0,
            "auc_media_pliegues": float(np.mean(auc_pliegues)),
            "factible": False,
            "motivo": str(error),
        }

    metricas = evaluar(y_oof, p_oof, umbral)
    return {
        **metricas,
        "auc_media_pliegues": float(np.mean(auc_pliegues)),
        "factible": True,
        "motivo": "",
    }


def _metricas_trial(resultado: dict[str, Any]) -> dict[str, float]:
    """Return the per-trial metrics to log in MLflow (fixed names, no NaN)."""
    return {
        "recall_oof": float(resultado["recall"]),
        "precision_oof": float(resultado["precision"]),
        "f1_oof": float(resultado["f1"]),
        "auc_oof": float(resultado["auc_roc"]),
        "umbral_oof": float(resultado["umbral"]),
        "auc_media_pliegues": float(resultado["auc_media_pliegues"]),
        "factible": 1.0 if resultado["factible"] else 0.0,
    }


def ajustar_hiperparametros(
    df: pd.DataFrame,
    semilla: int,
    n_trials: int = N_TRIALS,
    timeout: float | None = None,
    n_splits: int = N_SPLITS,
    precision_minima: float = PRECISION_MINIMA,
    epochs: int = EPOCHS,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "riesgo_ictus_tuning",
    study_name: str | None = None,
) -> dict[str, Any]:
    """Run an Optuna study on the training split and log it to MLflow.

    The validation split is used only after the study, to fit the best
    configuration on the full training split and report its candidate metrics
    with the ADR-001 threshold. The test split is discarded before the study.

    Args:
        df: Full dataset including the ``stroke`` column.
        semilla: Seed for the split, the folds, the sampler and the networks.
        n_trials: Number of Optuna trials.
        timeout: Optional time budget in seconds for the study.
        n_splits: Number of stratified folds on the training split (at least 2).
        precision_minima: Minimum validation precision for the threshold rule.
        epochs: Maximum epochs per network; EarlyStopping may stop earlier.
        tracking_uri: MLflow tracking URI.
        experiment_name: MLflow experiment that receives the study.
        study_name: Optional study name; defaults to ``m03-semilla-<semilla>``.

    Returns:
        A dict with the parent ``run_id``, the best trial and configuration,
        the out-of-fold score, the chosen threshold, the validation metrics at
        0.5 and at the chosen threshold, the split sizes, and the completed
        trials.

    Raises:
        ValueError: If an argument is out of range, a split has no positives, or
            no trial reaches ``precision_minima`` on the out-of-fold data.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if not 0 <= precision_minima <= 1:
        raise ValueError("precision_minima must be in [0, 1].")
    if timeout is not None and timeout <= 0:
        raise ValueError("timeout must be positive when provided.")

    train, validation, test = datos.dividir(
        df,
        semilla=semilla,
        prop_val=PROP_VAL,
        prop_test=PROP_TEST,
    )
    if train[TARGET].sum() == 0 or validation[TARGET].sum() == 0:
        raise ValueError("Train and validation need positive cases.")

    import mlflow
    import optuna
    from optuna.trial import TrialState

    pliegues = _preparar_pliegues(train, semilla, n_splits)
    study_name = study_name or f"m03-semilla-{semilla}"
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=semilla),
        study_name=study_name,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=study_name) as parent:
        mlflow.set_tags(
            {
                "fase": "ajuste_hiperparametros",
                "herramienta": "optuna",
                "particion_ajuste": "train_cv",
                "valido_produccion": "false",
            }
        )
        mlflow.log_params(
            {
                "modelo": "red_ajustada",
                "semilla": semilla,
                "n_trials": n_trials,
                "n_splits": n_splits,
                "epochs": epochs,
                "patience": PATIENCE,
                "precision_minima": precision_minima,
                "prop_val": PROP_VAL,
                "prop_test": PROP_TEST,
                "umbral": 0.5,
                "valido_produccion": False,
                "motivo_no_valido": MOTIVO_NO_VALIDO,
                "arquitecturas": " | ".join(ARQUITECTURAS),
            }
        )

        def objetivo(trial: Any) -> float:
            """Evaluate one configuration and log it as a nested run."""
            params = sugerir_parametros(trial)
            resultado = _evaluar_pliegues(pliegues, params, semilla, epochs, precision_minima)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.set_tags({"factible": str(resultado["factible"]).lower()})
                mlflow.log_params(_parametros_mlflow(params))
                mlflow.log_metrics(_metricas_trial(resultado))
            trial.set_user_attr("factible", bool(resultado["factible"]))
            trial.set_user_attr("params", params)
            trial.set_user_attr("auc_oof", float(resultado["auc_roc"]))
            return float(resultado["recall"])

        study.optimize(objetivo, n_trials=n_trials, timeout=timeout)

        completados = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
        factibles = [trial for trial in completados if trial.user_attrs.get("factible")]
        if not factibles:
            raise ValueError(
                "No trial reaches the minimum precision on the out-of-fold data."
            )
        mejor = max(
            factibles,
            key=lambda trial: (trial.value, trial.user_attrs.get("auc_oof", 0.0)),
        )
        params = mejor.user_attrs["params"]
        mlflow.log_params(_parametros_mlflow(params))
        mlflow.log_param("mejor_trial", mejor.number)
        mlflow.log_metric("mejor_recall_oof", float(mejor.value))
        mlflow.log_metric("mejor_auc_oof", float(mejor.user_attrs.get("auc_oof", 0.0)))
        mlflow.log_metric("trials_completados", len(completados))
        mlflow.log_metric("trials_factibles", len(factibles))

        # Retrain the best configuration on the full training split and evaluate
        # it on validation, which the study never used.
        X_train, processor = preprocesar(train)
        X_validation = processor.transformar(validation)
        y_train = train[TARGET].to_numpy()
        y_validation = validation[TARGET].to_numpy()
        params_modelo = {key: value for key, value in params.items() if key != "arquitectura"}
        model = RedDensa(
            epochs=epochs,
            patience=PATIENCE,
            class_weight="balanced",
            random_seed=semilla,
            **params_modelo,
        )
        model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
        probabilities = model.predict_proba(X_validation)
        umbral = elegir_umbral(y_validation, probabilities, precision_minima)
        metricas_05 = evaluar(y_validation, probabilities, 0.5)
        metricas_elegido = evaluar(y_validation, probabilities, umbral)

        mlflow.log_param("umbral_elegido", umbral)
        mlflow.log_metrics(
            {
                **metricas_05,
                **{
                    f"{name}_umbral_elegido": metricas_elegido[name]
                    for name in METRICAS_UMBRAL_ELEGIDO
                },
            }
        )

        configuracion = {
            "estudio": study_name,
            "mejor_trial": mejor.number,
            "semilla": semilla,
            "n_trials": n_trials,
            "n_splits": n_splits,
            "epochs": epochs,
            "patience": PATIENCE,
            "precision_minima": precision_minima,
            "prop_val": PROP_VAL,
            "prop_test": PROP_TEST,
            "modelo": "red_ajustada",
            "umbral": 0.5,
            "umbral_elegido": umbral,
            "particion": "validacion",
            "valido_produccion": False,
            "motivo_no_valido": MOTIVO_NO_VALIDO,
            "recall_oof": float(mejor.value),
            "auc_oof": float(mejor.user_attrs.get("auc_oof", 0.0)),
            "configuracion": {
                **{
                    key: (list(value) if isinstance(value, tuple) else value)
                    for key, value in params_modelo.items()
                },
            },
            "metricas_validacion": dict(metricas_elegido),
            "metricas_validacion_05": dict(metricas_05),
        }
        with TemporaryDirectory() as directory:
            package_dir = Path(directory)
            guardar_paquete(package_dir, model, processor, configuracion)
            mlflow.log_artifact(str(package_dir / "paquete.zip"), artifact_path="modelo")
            (package_dir / "mejor_config.json").write_text(
                json.dumps(configuracion, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(package_dir / "mejor_config.json"))

        run_id = parent.info.run_id
        return {
            "run_id": run_id,
            "estudio": study_name,
            "mejor_trial": mejor.number,
            "mejor_config": params,
            "recall_oof": float(mejor.value),
            "auc_oof": float(mejor.user_attrs.get("auc_oof", 0.0)),
            "umbral_elegido": umbral,
            "metricas_validacion": metricas_elegido,
            "metricas_validacion_05": metricas_05,
            "filas_train": len(train),
            "filas_validation": len(validation),
            "filas_test": len(test),
            "trials": [
                {
                    "numero": trial.number,
                    "valor": trial.value,
                    "factible": bool(trial.user_attrs.get("factible", False)),
                }
                for trial in completados
            ],
        }


def main(argv: list[str] | None = None) -> int:
    """Load the configuration and the dataset, run the study and print a summary."""
    parser = argparse.ArgumentParser(
        description="Ajusta hiperparámetros de la red densa con Optuna y los registra en MLflow."
    )
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="Número de trials de Optuna.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo del estudio en segundos (opcional).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=N_SPLITS,
        help="Pliegues de la validación cruzada sobre train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Épocas máximas de cada red (EarlyStopping puede parar antes).",
    )
    parser.add_argument(
        "--estudio",
        help="Nombre del estudio (por defecto m03-semilla-<semilla>).",
    )
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuración: {args.config}")
    try:
        config = cargar_config(args.config)
        df = pd.read_csv(config.data_path)
        resultado = ajustar_hiperparametros(
            df,
            semilla=config.random_seed,
            n_trials=args.trials,
            timeout=args.timeout,
            n_splits=args.n_splits,
            epochs=args.epochs,
            tracking_uri=config.mlflow_tracking_uri,
            experiment_name=f"{config.mlflow_experiment_name}{TUNING_EXPERIMENT_SUFFIX}",
            study_name=args.estudio,
        )
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"No se pudo completar el ajuste: {error}\n")

    params = resultado["mejor_config"]
    metricas = resultado["metricas_validacion"]
    print(f"Estudio: {resultado['estudio']} | mejor trial: {resultado['mejor_trial']}")
    print(
        f"Configuración: arquitectura={params['arquitectura']} "
        f"dropout={params['dropout']:.1f} l2={params['l2']:.2e} "
        f"learning_rate={params['learning_rate']:.2e} batch_size={params['batch_size']}"
    )
    print(
        f"Validación cruzada (train): recall={resultado['recall_oof']:.3f} "
        f"auc={resultado['auc_oof']:.3f}"
    )
    print(
        f"Validación (umbral {resultado['umbral_elegido']:.4f}): "
        f"recall={metricas['recall']:.3f} precision={metricas['precision']:.3f} "
        f"f1={metricas['f1']:.3f} auc_roc={metricas['auc_roc']:.3f}"
    )
    print(f"Ejecución de MLflow: {resultado['run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
