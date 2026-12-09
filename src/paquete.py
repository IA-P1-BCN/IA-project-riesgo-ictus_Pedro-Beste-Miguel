"""Save and load the final model package: model, preprocessor and configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.modelos import ModeloRiesgo
from src.preprocesado import Preprocesador


def guardar_paquete(
    directorio: Path,
    modelo: ModeloRiesgo,
    preprocesador: Preprocesador,
    config: dict[str, Any],
) -> None:
    """Write the model, the fitted preprocessor and the run configuration to ``directorio``.

    Args:
        directorio: Target folder (created if missing), e.g. ``modelos/``.
        modelo: Trained model.
        preprocesador: Preprocessor fitted on the training split.
        config: JSON-serialisable configuration (threshold, seed, model type, metrics).

    Raises:
        NotImplementedError: Until E-07 is merged.
    """
    raise NotImplementedError("E-07: implementar guardar_paquete")


def cargar_paquete(
    directorio: Path,
) -> tuple[ModeloRiesgo, Preprocesador, dict[str, Any]]:
    """Load a package written by ``guardar_paquete``.

    Args:
        directorio: Folder containing the package.

    Returns:
        ``(modelo, preprocesador, config)``.

    Raises:
        NotImplementedError: Until E-07 is merged.
        FileNotFoundError: If the package is incomplete.
    """
    raise NotImplementedError("E-07: implementar cargar_paquete")
