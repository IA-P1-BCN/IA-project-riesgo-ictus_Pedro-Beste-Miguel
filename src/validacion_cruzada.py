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

The nested variant (``validar_cruzado_anidado``) removes the optimism from the
threshold choice: inside every outer fold, the threshold is chosen by an inner
cross-validation on the outer training rows and then evaluated on the outer
validation rows, which the threshold never saw. Its metrics estimate the whole
procedure (fit the model and choose the threshold), not just the fitted model.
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
N_SPLITS_INTERNOS = 3

RESUMEN_CLAVES = ("umbral", "recall", "precision", "f1", "auc_roc")


def _partir_desarrollo(
    df: pd.DataFrame,
    semilla: int,
    prop_val: float,
    prop_test: float,
) -> tuple[pd.DataFrame, int]:
    """Return train + validation and its positive count; the test rows are dropped."""
    train, validation, _reserved_test = datos.dividir(
        df,
        semilla=semilla,
        prop_val=prop_val,
        prop_test=prop_test,
    )
    desarrollo = pd.concat([train, validation])
    return desarrollo, int(desarrollo[TARGET].sum())


def _resumen(pliegues: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Return the mean and sample standard deviation of each summary key."""
    return {
        clave: {
            "media": float(np.mean([pliegue[clave] for pliegue in pliegues])),
            "desviacion": float(np.std([pliegue[clave] for pliegue in pliegues], ddof=1)),
        }
        for clave in RESUMEN_CLAVES
    }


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

    desarrollo, positivos = _partir_desarrollo(df, semilla, prop_val, prop_test)
    y = desarrollo[TARGET].to_numpy()
    negativos = int(len(desarrollo) - positivos)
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

    return {
        "n_splits": n_splits,
        "filas_desarrollo": len(desarrollo),
        "positivos_desarrollo": positivos,
        "pliegues": pliegues,
        "resumen": _resumen(pliegues),
    }


def validar_cruzado_anidado(
    df: pd.DataFrame,
    semilla: int,
    n_splits: int = N_SPLITS,
    n_splits_internos: int = N_SPLITS_INTERNOS,
    precision_minima: float = PRECISION_MINIMA,
    prop_val: float = PROP_VAL,
    prop_test: float = PROP_TEST,
) -> dict[str, Any]:
    """Run nested stratified cross-validation of the baseline on train + validation.

    Inside every outer fold, an inner cross-validation on the outer training
    rows produces out-of-fold probabilities, and the threshold is chosen on
    those with ``elegir_umbral``. The threshold is then applied to the outer
    validation rows, which never took part in choosing it. This removes the
    optimism of ``validar_cruzado``, where the threshold is chosen on the same
    rows it is evaluated on.

    The threshold is chosen with models fitted on inner training folds (about
    ``(n_splits_internos - 1) / n_splits_internos`` of the outer training
    rows), while the model evaluated with that threshold is fitted on all the
    outer training rows. Their probability scales can differ, so the threshold
    is not exactly calibrated for the outer model. That is a known limitation
    of nested cross-validation, not an error: it avoids the optimistic
    threshold choice, but it does not guarantee calibration.

    Args:
        df: Full dataset, including the ``stroke`` column.
        semilla: Seed for the split, the folds and the model.
        n_splits: Number of outer stratified folds (at least 2).
        n_splits_internos: Number of inner stratified folds used to choose each
            outer fold's threshold (at least 2).
        precision_minima: Minimum precision used to choose the threshold
            (ADR-001).
        prop_val: Fraction reserved for validation in the outer split.
        prop_test: Fraction reserved for test in the outer split; the test rows
            never take part in the cross-validation.

    Returns:
        A dict with ``n_splits``, ``n_splits_internos``, ``filas_desarrollo``,
        ``positivos_desarrollo``, ``pliegues`` (one dict per outer fold with its
        sizes, the threshold chosen with the inner folds and the outer metrics)
        and ``resumen`` (mean and standard deviation of the outer metrics).

    Raises:
        ValueError: If a fold count is below 2, ``precision_minima`` is outside
            ``[0, 1]``, or the development set does not have enough rows of each
            class to build the outer and inner folds.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_splits_internos < 2:
        raise ValueError("n_splits_internos must be at least 2.")
    if not 0 <= precision_minima <= 1:
        raise ValueError("precision_minima must be in [0, 1].")

    desarrollo, positivos = _partir_desarrollo(df, semilla, prop_val, prop_test)
    y = desarrollo[TARGET].to_numpy()
    negativos = int(len(desarrollo) - positivos)
    if min(positivos, negativos) < n_splits:
        raise ValueError(
            "The development set needs at least n_splits rows of each class "
            f"({positivos} positives, {negativos} negatives, {n_splits} folds)."
        )
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    outer_splits = list(outer.split(desarrollo, y))
    # Check each outer training set exactly: global class counts are not enough
    # because stratification can leave one fold with fewer rows of a class.
    for numero, (indices_train, _) in enumerate(outer_splits, start=1):
        y_fold = y[indices_train]
        positivos_fold = int(y_fold.sum())
        negativos_fold = int(len(y_fold) - positivos_fold)
        if min(positivos_fold, negativos_fold) < n_splits_internos:
            raise ValueError(
                "Each outer training set needs at least n_splits_internos rows of each class "
                f"(fold {numero}: {positivos_fold} positives, {negativos_fold} negatives, "
                f"{n_splits_internos} inner folds)."
            )

    pliegues: list[dict[str, Any]] = []
    for numero, (indices_train, indices_val) in enumerate(outer_splits, start=1):
        outer_train = desarrollo.iloc[indices_train]
        outer_val = desarrollo.iloc[indices_val]
        y_outer_train = outer_train[TARGET].to_numpy()

        inner = StratifiedKFold(
            n_splits=n_splits_internos,
            shuffle=True,
            random_state=semilla + numero,
        )
        y_internos: list[np.ndarray] = []
        p_internos: list[np.ndarray] = []
        for indices_itrain, indices_ival in inner.split(outer_train, y_outer_train):
            inner_train = outer_train.iloc[indices_itrain]
            inner_val = outer_train.iloc[indices_ival]
            X_inner_train, inner_processor = preprocesar(inner_train)
            X_inner_val = inner_processor.transformar(inner_val)
            inner_model = RegresionLogisticaRiesgo(semilla=semilla).fit(
                X_inner_train, inner_train[TARGET].to_numpy()
            )
            y_internos.append(inner_val[TARGET].to_numpy())
            p_internos.append(inner_model.predict_proba(X_inner_val))
        umbral = elegir_umbral(
            np.concatenate(y_internos),
            np.concatenate(p_internos),
            precision_minima,
        )

        X_train, processor = preprocesar(outer_train)
        X_val = processor.transformar(outer_val)
        model = RegresionLogisticaRiesgo(semilla=semilla).fit(X_train, y_outer_train)
        probabilities = model.predict_proba(X_val)
        metricas = evaluar(outer_val[TARGET].to_numpy(), probabilities, umbral)
        pliegues.append(
            {
                "pliegue": numero,
                "n_train": len(outer_train),
                "n_val": len(outer_val),
                "positivos": int(outer_val[TARGET].sum()),
                **metricas,
            }
        )

    return {
        "n_splits": n_splits,
        "n_splits_internos": n_splits_internos,
        "filas_desarrollo": len(desarrollo),
        "positivos_desarrollo": positivos,
        "pliegues": pliegues,
        "resumen": _resumen(pliegues),
    }


def imprimir_resultado(resultado: dict[str, Any], internos: bool = False) -> None:
    """Print the per-fold table and the mean ± standard deviation summary."""
    if internos:
        cabecera = (
            f"Validacion cruzada anidada del baseline: {resultado['n_splits']} pliegues externos y "
            f"{resultado['n_splits_internos']} internos sobre {resultado['filas_desarrollo']} filas "
            f"({resultado['positivos_desarrollo']} positivos de desarrollo)"
        )
    else:
        cabecera = (
            f"Validacion cruzada del baseline: {resultado['n_splits']} pliegues sobre "
            f"{resultado['filas_desarrollo']} filas ({resultado['positivos_desarrollo']} positivos de desarrollo)"
        )
    print(cabecera)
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
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="Numero de pliegues externos.")
    parser.add_argument(
        "--anidado",
        action="store_true",
        help="Elige el umbral con pliegues internos para no sesgar las metricas.",
    )
    parser.add_argument(
        "--pliegues-internos",
        type=int,
        default=None,
        help="Numero de pliegues internos (requiere --anidado).",
    )
    args = parser.parse_args(argv)
    if args.pliegues_internos is not None and not args.anidado:
        parser.error("--pliegues-internos solo se puede usar con --anidado")
    if args.config is not None and not args.config.is_file():
        parser.error(f"No existe el archivo de configuracion: {args.config}")
    pliegues_internos = (
        N_SPLITS_INTERNOS if args.pliegues_internos is None else args.pliegues_internos
    )
    try:
        config = cargar_config(args.config)
        df = pd.read_csv(config.data_path)
        if args.anidado:
            resultado = validar_cruzado_anidado(
                df,
                semilla=config.random_seed,
                n_splits=args.n_splits,
                n_splits_internos=pliegues_internos,
            )
        else:
            resultado = validar_cruzado(df, semilla=config.random_seed, n_splits=args.n_splits)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"No se pudo completar la validacion cruzada: {error}\n")
    imprimir_resultado(resultado, internos=args.anidado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
