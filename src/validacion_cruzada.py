"""Cross-validation of the logistic baseline (M-02).

The cross-validation runs on the development set (train + validation), so the
test split stays reserved. Inside every fold the preprocessor is fitted only on
the fold's training rows, and the threshold is chosen on the fold's validation
rows with the same rule as the final model (ADR-001: maximum recall subject to
a minimum precision).

The per-fold metrics use the threshold chosen on that same fold, so they are a
little optimistic. The purpose of this report is the *dispersion* of the
threshold and the metrics between folds: it shows how stable the validation
choice is, not an unbiased final estimate.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import datos
from src.config import cargar_config
from src.evaluacion import elegir_umbral, evaluar
from src.modelos import RegresionLogisticaRiesgo
from src.preprocesado import TARGET, preprocesar

# Keep in sync with ``src/train.py``; ``tests/test_validacion_cruzada.py``
# checks that the values do not drift apart.
PROP_VAL = 0.15
PROP_TEST = 0.20
PRECISION_MINIMA = 0.20
N_SPLITS = 5

RESUMEN_CLAVES = ("umbral", "recall", "precision", "f1", "auc_roc")


def validar_cruzado(
    df: pd.DataFrame,
    semilla: int,
    n_splits: int = N_SPLITS,
    precision_minima: float = PRECISION_MINIMA,
    prop_val: float = PROP_VAL,
    prop_test: float = PROP_TEST,
) -> dict[str, Any]:
    """Run stratified k-fold cross-validation of the baseline on train + validation.

    Args:
        df: Full dataset, including the ``stroke`` column.
        semilla: Seed for the split, the folds and the model.
        n_splits: Number of stratified folds (at least 2).
        precision_minima: Minimum validation precision used to choose each fold's
            threshold (ADR-001).
        prop_val: Fraction reserved for validation in the outer split.
        prop_test: Fraction reserved for test in the outer split; the test rows
            never take part in the cross-validation.

    Returns:
        A dict with ``n_splits``, ``filas_desarrollo``, ``positivos_desarrollo``,
        ``pliegues`` (one dict per fold with sizes, threshold and metrics) and
        ``resumen`` (mean and standard deviation of the threshold and metrics).

    Raises:
        ValueError: If ``n_splits < 2``, ``precision_minima`` is outside
            ``[0, 1]``, or the development set does not have enough rows of each
            class to build the folds.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0 <= precision_minima <= 1:
        raise ValueError("precision_minima must be in [0, 1].")

    train, validation, _reserved_test = datos.dividir(
        df,
        semilla=semilla,
        prop_val=prop_val,
        prop_test=prop_test,
    )
    desarrollo = pd.concat([train, validation])
    y = desarrollo[TARGET].to_numpy()
    positivos = int(y.sum())
    negativos = int(len(y) - positivos)
    if min(positivos, negativos) < n_splits:
        raise ValueError(
            "The development set needs at least n_splits rows of each class "
            f"({positivos} positives, {negativos} negatives, {n_splits} folds)."
        )

    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    pliegues: list[dict[str, Any]] = []
    for numero, (indices_train, indices_val) in enumerate(folds.split(desarrollo, y), start=1):
        fold_train = desarrollo.iloc[indices_train]
        fold_val = desarrollo.iloc[indices_val]
        X_train, processor = preprocesar(fold_train)
        X_val = processor.transformar(fold_val)

        model = RegresionLogisticaRiesgo(semilla=semilla).fit(
            X_train, fold_train[TARGET].to_numpy()
        )
        probabilities = model.predict_proba(X_val)
        umbral = elegir_umbral(fold_val[TARGET].to_numpy(), probabilities, precision_minima)
        metricas = evaluar(fold_val[TARGET].to_numpy(), probabilities, umbral)
        pliegues.append(
            {
                "pliegue": numero,
                "n_train": len(fold_train),
                "n_val": len(fold_val),
                "positivos": int(fold_val[TARGET].sum()),
                **metricas,
            }
        )

    resumen = {
        clave: {
            "media": float(np.mean([pliegue[clave] for pliegue in pliegues])),
            "desviacion": float(np.std([pliegue[clave] for pliegue in pliegues], ddof=1)),
        }
        for clave in RESUMEN_CLAVES
    }
    return {
        "n_splits": n_splits,
        "filas_desarrollo": len(desarrollo),
        "positivos_desarrollo": positivos,
        "pliegues": pliegues,
        "resumen": resumen,
    }


def imprimir_resultado(resultado: dict[str, Any]) -> None:
    """Print the per-fold table and the mean ± standard deviation summary."""
    print(
        f"Validacion cruzada del baseline: {resultado['n_splits']} pliegues sobre "
        f"{resultado['filas_desarrollo']} filas ({resultado['positivos_desarrollo']} positivos de desarrollo)"
    )
    print("Pliegue  Train   Val  Pos    Umbral  Recall  Precision  F1     AUC")
    for pliegue in resultado["pliegues"]:
        print(
            f"{pliegue['pliegue']:>6}  {pliegue['n_train']:>5}  {pliegue['n_val']:>3}  "
            f"{pliegue['positivos']:>3}  {pliegue['umbral']:>7.4f}  "
            f"{pliegue['recall']:>6.3f}  {pliegue['precision']:>9.3f}  "
            f"{pliegue['f1']:>5.3f}  {pliegue['auc_roc']:>5.3f}"
        )
    print("Resumen (media +/- desviacion):")
    for clave in RESUMEN_CLAVES:
        resumen = resultado["resumen"][clave]
        print(f"  {clave:>9}: {resumen['media']:.4f} +/- {resumen['desviacion']:.4f}")


def main(argv: list[str] | None = None) -> int:
    """Load the configuration and the dataset, run the cross-validation and print it."""
    parser = argparse.ArgumentParser(description="Validacion cruzada del baseline logistico.")
    parser.add_argument("--config", type=Path, help="Ruta al archivo .env del experimento.")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="Numero de pliegues.")
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuracion: {args.config}")
    try:
        config = cargar_config(args.config)
        df = pd.read_csv(config.data_path)
        resultado = validar_cruzado(df, semilla=config.random_seed, n_splits=args.n_splits)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"No se pudo completar la validacion cruzada: {error}\n")
    imprimir_resultado(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
