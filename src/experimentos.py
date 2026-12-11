"""Candidate factories for the five MLflow experiments of #18.

Each factory has the signature ``(semilla: int) -> ModeloRiesgo`` expected by
``src.train --modelo src.experimentos:<nombre>``. The baseline (``baseline``)
and the default dense network (``keras``) are registered directly by
``src.train``; this module only adds the three network variants.

Every candidate keeps the same data split, the same validation metrics and the
same threshold rule (ADR-001). Only the network configuration changes.
"""

from __future__ import annotations

from src.modelos import RedDensa

# Epoch budget shared by the candidates. It equals the default of RedDensa, so
# the real experiments train with the same budget as ``--modelo keras``. Tests
# replace it with a small value to keep the integration run fast.
EPOCHS = 100


def red_pequena(semilla: int) -> RedDensa:
    """Dense network with a single hidden layer of 32 units.

    Compared with the default ``(64, 32)`` network, it tests whether less
    capacity generalises better on this small dataset.

    Args:
        semilla: Seed used for reproducibility.

    Returns:
        An unfitted ``RedDensa`` configured with ``hidden_units=(32,)``.
    """
    return RedDensa(hidden_units=(32,), epochs=EPOCHS, random_seed=semilla)


def red_regularizada(semilla: int) -> RedDensa:
    """Dense network with stronger dropout and L2 regularisation.

    Dropout rises from 0.3 to 0.5 and the L2 penalty from 1e-4 to 1e-3, to
    check whether heavier regularisation reduces the train/validation gap.

    Args:
        semilla: Seed used for reproducibility.

    Returns:
        An unfitted ``RedDensa`` configured with ``dropout=0.5`` and ``l2=1e-3``.
    """
    return RedDensa(dropout=0.5, l2=1e-3, epochs=EPOCHS, random_seed=semilla)


def red_sin_pesos(semilla: int) -> RedDensa:
    """Dense network trained without class weights.

    It is the comparison that justifies ``class_weight="balanced"`` under
    ADR-001: same network, no reweighting of the positive class.

    Args:
        semilla: Seed used for reproducibility.

    Returns:
        An unfitted ``RedDensa`` configured with ``class_weight=None``.
    """
    return RedDensa(class_weight=None, epochs=EPOCHS, random_seed=semilla)
