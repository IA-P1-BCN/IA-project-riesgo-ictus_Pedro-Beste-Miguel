"""Tests for the baseline cross-validation (M-02)."""

from __future__ import annotations

import numpy as np
import pytest

from src import train
from src import validacion_cruzada as vc
from tests.datos_sinteticos import generar_df_sintetico


def _df(n: int = 300, prop_positivos: float = 0.2):
    return generar_df_sintetico(n=n, prop_positivos=prop_positivos)


def test_devuelve_un_resultado_por_pliegue():
    resultado = vc.validar_cruzado(_df(), semilla=42, n_splits=3)

    assert resultado["n_splits"] == 3
    assert len(resultado["pliegues"]) == 3
    for pliegue in resultado["pliegues"]:
        assert pliegue["n_train"] > 0
        assert pliegue["n_val"] > 0
        assert pliegue["positivos"] > 0
        assert 0 <= pliegue["umbral"] <= 1
        assert {"recall", "precision", "f1", "auc_roc", "tn", "fp", "fn", "tp"} <= pliegue.keys()
        # Each fold's threshold comes from elegir_umbral, so its precision meets the rule.
        assert pliegue["precision"] >= vc.PRECISION_MINIMA - 1e-9

    assert set(resultado["resumen"]) == set(vc.RESUMEN_CLAVES)
    for resumen in resultado["resumen"].values():
        assert resumen["desviacion"] >= 0
        assert np.isfinite(resumen["media"])


def test_la_media_del_resumen_coincide_con_los_pliegues():
    resultado = vc.validar_cruzado(_df(), semilla=42, n_splits=3)

    for clave in vc.RESUMEN_CLAVES:
        valores = [pliegue[clave] for pliegue in resultado["pliegues"]]
        assert resultado["resumen"][clave]["media"] == pytest.approx(float(np.mean(valores)))
        assert resultado["resumen"][clave]["desviacion"] == pytest.approx(
            float(np.std(valores, ddof=1))
        )


def test_es_reproducible_con_la_misma_semilla():
    primero = vc.validar_cruzado(_df(), semilla=7, n_splits=3)
    segundo = vc.validar_cruzado(_df(), semilla=7, n_splits=3)

    assert [pliegue["umbral"] for pliegue in primero["pliegues"]] == [
        pliegue["umbral"] for pliegue in segundo["pliegues"]
    ]


def test_cada_pliegue_ajusta_su_propio_preprocesador(monkeypatch):
    llamadas: list[int] = []
    original = vc.preprocesar

    def espia(df, preprocesador=None):
        llamadas.append(len(df))
        return original(df, preprocesador)

    monkeypatch.setattr(vc, "preprocesar", espia)
    resultado = vc.validar_cruzado(_df(n=300), semilla=42, n_splits=4)

    assert len(llamadas) == 4
    # Cada ajuste recibe solo el train de su pliegue, nunca el desarrollo completo.
    assert all(filas < resultado["filas_desarrollo"] for filas in llamadas)


def test_rechaza_menos_de_dos_pliegues():
    with pytest.raises(ValueError, match="n_splits"):
        vc.validar_cruzado(_df(), semilla=42, n_splits=1)


def test_rechaza_precision_minima_fuera_de_rango():
    with pytest.raises(ValueError, match="precision_minima"):
        vc.validar_cruzado(_df(), semilla=42, n_splits=3, precision_minima=1.5)


def test_rechaza_desarrollo_sin_positivos_suficientes():
    # Cuatro positivos: el split externo estratificado funciona, pero el
    # desarrollo se queda con tres y no da para cinco pliegues.
    df = generar_df_sintetico(n=100, prop_positivos=0.2, semilla=3)
    df["stroke"] = 0
    df.loc[df.index[:4], "stroke"] = 1

    with pytest.raises(ValueError, match="n_splits"):
        vc.validar_cruzado(df, semilla=42, n_splits=5)


def test_constantes_coinciden_con_train():
    assert (vc.PROP_VAL, vc.PROP_TEST, vc.PRECISION_MINIMA) == (
        train.PROP_VAL,
        train.PROP_TEST,
        train.PRECISION_MINIMA,
    )
