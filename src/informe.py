"""Render the performance report (Markdown) from the evaluation metrics.

The report is built from the ``Metricas`` dictionaries returned by ``evaluar``
(see ``src/evaluacion.py``), so every experiment is reported with the same
layout. Numbers use the Spanish decimal comma and three decimals, matching the
README, and the decision threshold keeps four decimals.
"""

from __future__ import annotations

from collections.abc import Mapping

from src.evaluacion import Metricas

__all__ = ["generar_informe"]

REQUIRED_METRICS = (
    "recall",
    "precision",
    "f1",
    "auc_roc",
    "tn",
    "fp",
    "fn",
    "tp",
    "umbral",
)

DIFFERENCE_METRICS = ("recall", "precision", "f1", "auc_roc")

METRIC_LABELS = {
    "recall": "Recall",
    "precision": "Precisión",
    "f1": "F1",
    "auc_roc": "AUC-ROC",
}

# RF-06: a train/test gap above five points is an alarm to explain, never a
# number to tune against the test split.
ALARM_THRESHOLD = 0.05


def generar_informe(
    resultados: Mapping[str, Metricas],
    *,
    ic: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    titulo: str | None = "Informe de rendimiento",
    nivel_confianza: float = 0.95,
) -> str:
    """Render a Markdown report from the metrics of each partition.

    Args:
        resultados: Metrics per partition, e.g. ``{"train": ..., "test": ...}``.
            Every value must be a ``Metricas`` dict as returned by ``evaluar``.
        ic: Optional bootstrap intervals per partition and metric, e.g.
            ``{"test": {"recall": (0.420, 0.698)}}``. Reported as given.
        titulo: Optional ``##`` heading; ``None`` omits it.
        nivel_confianza: Confidence level of ``ic``, shown as a percentage.

    Returns:
        Markdown text ending with a newline.

    Raises:
        ValueError: If there are no partitions, a value is not a mapping, or a
            partition is missing required metrics.
    """
    _validar(resultados)

    bloques: list[str] = []
    if titulo:
        bloques.append(f"## {titulo}")

    umbral = _umbral(resultados)
    bloques.append(
        f"Umbral de decisión: **{formatear_decimal(umbral, 4)}** (elegido en validación)."
    )
    bloques.append(_tabla_metricas(resultados))
    bloques.append("**Matriz de confusión**\n\n" + _tabla_confusion(resultados))

    if ic:
        bloques.extend(_bloques_intervalos(ic, nivel_confianza))

    diferencias = _bloque_diferencias(resultados)
    if diferencias:
        bloques.append(diferencias)

    return "\n\n".join(bloques) + "\n"


def _validar(resultados: Mapping[str, Metricas]) -> None:
    if not resultados:
        raise ValueError("At least one partition is required.")
    for nombre, metricas in resultados.items():
        if not isinstance(metricas, Mapping):
            raise ValueError(f"Partition {nombre!r} is not a mapping of metrics.")
        faltan = [clave for clave in REQUIRED_METRICS if clave not in metricas]
        if faltan:
            raise ValueError(
                f"Partition {nombre!r} is missing metrics: {', '.join(faltan)}."
            )


def _umbral(resultados: Mapping[str, Metricas]) -> float:
    if "test" in resultados:
        return float(resultados["test"]["umbral"])
    return float(next(iter(resultados.values()))["umbral"])


def formatear_decimal(valor: float, digitos: int = 3) -> str:
    """Format a number with a decimal comma, as used in the reports and the app."""
    return f"{valor:.{digitos}f}".replace(".", ",")


def _decimal_con_signo(valor: float, digitos: int = 3) -> str:
    return f"{valor:+.{digitos}f}".replace(".", ",")


def _tabla_metricas(resultados: Mapping[str, Metricas]) -> str:
    lineas = [
        "| Partición | Recall | Precisión | F1 | AUC-ROC | Positivos |",
        "|---|---|---|---|---|---|",
    ]
    for nombre, metricas in resultados.items():
        positivos = int(metricas["tp"]) + int(metricas["fn"])
        lineas.append(
            f"| {nombre} | {formatear_decimal(metricas['recall'])} "
            f"| {formatear_decimal(metricas['precision'])} "
            f"| {formatear_decimal(metricas['f1'])} "
            f"| {formatear_decimal(metricas['auc_roc'])} "
            f"| {positivos} |"
        )
    return "\n".join(lineas)


def _tabla_confusion(resultados: Mapping[str, Metricas]) -> str:
    lineas = ["| Partición | TN | FP | FN | TP |", "|---|---|---|---|---|"]
    for nombre, metricas in resultados.items():
        lineas.append(
            f"| {nombre} | {int(metricas['tn'])} | {int(metricas['fp'])} "
            f"| {int(metricas['fn'])} | {int(metricas['tp'])} |"
        )
    return "\n".join(lineas)


def _bloques_intervalos(
    ic: Mapping[str, Mapping[str, tuple[float, float]]],
    nivel_confianza: float,
) -> list[str]:
    nivel = f"{nivel_confianza * 100:g} %"
    bloques = []
    for particion, metricas in ic.items():
        lineas = [f"**Intervalos de confianza (bootstrap, {nivel}) en {particion}:**", ""]
        for clave, (bajo, alto) in metricas.items():
            nombre = METRIC_LABELS.get(clave, clave)
            lineas.append(f"- {nombre}: [{formatear_decimal(bajo)}; {formatear_decimal(alto)}].")
        bloques.append("\n".join(lineas))
    return bloques


def _bloque_diferencias(resultados: Mapping[str, Metricas]) -> str | None:
    if "train" not in resultados or "test" not in resultados:
        return None

    entrenamiento, prueba = resultados["train"], resultados["test"]
    lineas = ["**Diferencia test - train:**", ""]
    for clave in DIFFERENCE_METRICS:
        diferencia = float(prueba[clave]) - float(entrenamiento[clave])
        if abs(diferencia) > ALARM_THRESHOLD:
            estado = "alarma: supera los 5 puntos"
        else:
            estado = "dentro del margen de 5 puntos"
        lineas.append(
            f"- {METRIC_LABELS[clave]}: {_decimal_con_signo(diferencia)} ({estado})."
        )
    return "\n".join(lineas)
