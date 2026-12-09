"""Stratified train / validation / test splitting."""

from __future__ import annotations

import pandas as pd

from src.preprocesado import TARGET


def dividir(
    df: pd.DataFrame,
    semilla: int,
    prop_val: float = 0.2,
    prop_test: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into train, validation and test, stratified by ``TARGET``.

    The test split must be used once per final model (see ``specs/evaluacion.md``).

    Args:
        df: Full dataset including the ``stroke`` column.
        semilla: Random seed for reproducibility.
        prop_val: Fraction of rows for validation.
        prop_test: Fraction of rows for test.

    Returns:
        ``(train, val, test)`` DataFrames with disjoint rows.

    Raises:
        NotImplementedError: Until E-03 is merged.
        ValueError: If the proportions are not in (0, 1) or sum to 1 or more.
    """
    raise NotImplementedError("E-03: implementar dividir")


__all__ = ["dividir", "TARGET"]
