"""Train the logistic regression baseline (E-04) following ADR-001.

Flow: stratified split -> preprocessing fitted on train -> training with
``class_weight='balanced'`` -> threshold chosen on validation -> one evaluation
on test. MLflow logging and model packaging are handled by E-09 and E-07.

Run with ``python src/train.py`` or ``python -m src.train`` from the project root.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make ``src`` importable when this file is run as a script (``python src/train.py``).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402  (imports after sys.path setup)

from src import datos  # noqa: E402
from src.config import cargar_config  # noqa: E402
from src.evaluacion import (  # noqa: E402
    Metricas,
    elegir_umbral,
    evaluar,
    intervalo_bootstrap,
    intervalo_bootstrap_diferencia_recall,
)
from src.modelos import RegresionLogisticaRiesgo  # noqa: E402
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


def main() -> None:
    """Load the configuration and the dataset, train the baseline and print the report."""
    cfg = cargar_config()
    df = pd.read_csv(cfg.data_path)
    resultado = entrenar_baseline(df, semilla=cfg.random_seed)
    _imprimir_informe(resultado)


if __name__ == "__main__":
    main()
