"""Synthetic dataset with the same columns as ``stroke_dataset.csv``.

Lets every team member test their part without waiting for the real data.
The values are random but plausible; they carry no clinical meaning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generar_df_sintetico(n: int = 200, semilla: int = 42, prop_positivos: float = 0.05) -> pd.DataFrame:
    """Return ``n`` synthetic rows with the dataset columns and ``stroke`` labels.

    Args:
        n: Number of rows.
        semilla: Seed for reproducibility.
        prop_positivos: Fraction of rows with ``stroke == 1``.

    Returns:
        DataFrame with columns ``gender``, ``age``, ``hypertension``, ``heart_disease``,
        ``ever_married``, ``work_type``, ``Residence_type``, ``avg_glucose_level``,
        ``bmi``, ``smoking_status`` and ``stroke``. ``bmi`` contains a few NaN values,
        as in the real dataset.
    """
    rng = np.random.default_rng(semilla)
    stroke = (rng.random(n) < prop_positivos).astype(int)
    if n > 0 and stroke.sum() == 0:
        stroke[0] = 1  # guarantee at least one positive for stratified tests

    bmi = rng.normal(28, 6, n).round(1)
    bmi[rng.random(n) < 0.03] = np.nan

    return pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], n),
            "age": rng.uniform(1, 82, n).round(1),
            "hypertension": rng.integers(0, 2, n),
            "heart_disease": rng.integers(0, 2, n),
            "ever_married": rng.choice(["No", "Yes"], n),
            "work_type": rng.choice(["Govt_job", "Private", "Self-employed", "children"], n),
            "Residence_type": rng.choice(["Rural", "Urban"], n),
            "avg_glucose_level": rng.normal(105, 35, n).round(2),
            "bmi": bmi,
            "smoking_status": rng.choice(["Unknown", "formerly smoked", "never smoked", "smokes"], n),
            "stroke": stroke,
        }
    )
