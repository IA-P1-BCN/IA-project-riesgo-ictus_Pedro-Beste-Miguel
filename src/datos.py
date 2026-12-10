"""Stratified train / validation / test splitting."""

from __future__ import annotations

from math import ceil

import pandas as pd
from sklearn.model_selection import train_test_split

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
        prop_val: Fraction of the full dataset reserved for validation.
        prop_test: Fraction of the full dataset reserved for test.

    Returns:
        ``(train, val, test)`` DataFrames with disjoint rows.

    Raises:
        ValueError: If the proportions are not in (0, 1) or sum to 1 or more.
    """
    if not (0 < prop_val < 1 and 0 < prop_test < 1 and prop_val + prop_test < 1):
        raise ValueError("Validation and test proportions must be positive and sum to less than 1.")

    development, test = train_test_split(
        df, test_size=prop_test, random_state=semilla, stratify=df[TARGET]
    )
    train, val = train_test_split(
        development,
        test_size=ceil(len(df) * prop_val),
        random_state=semilla,
        stratify=development[TARGET],
    )
    return train, val, test


__all__ = ["dividir", "TARGET"]
