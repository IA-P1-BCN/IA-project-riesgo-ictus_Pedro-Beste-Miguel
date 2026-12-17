"""Tests for the Markdown report generator (E-14)."""

from __future__ import annotations

import pytest

from src.informe import generar_informe


def _metricas(**cambios: object) -> dict[str, object]:
    datos: dict[str, object] = {
        "recall": 0.5,
        "precision": 0.2,
        "f1": 0.3,
        "auc_roc": 0.8,
        "accuracy": 0.9,
        "tn": 100,
        "fp": 20,
        "fn": 10,
        "tp": 10,
        "umbral": 0.5,
    }
    datos.update(cambios)
    return datos


PARTICIONES = {
    "train": _metricas(
        recall=0.615,
        precision=0.176,
        f1=0.274,
        auc_roc=0.847,
        tn=2612,
        fp=463,
        fn=62,
        tp=99,
        umbral=0.6898,
    ),
    "validación": _metricas(
        recall=0.568,
        precision=0.200,
        f1=0.296,
        auc_roc=0.838,
        tn=627,
        fp=84,
        fn=16,
        tp=21,
        umbral=0.6898,
    ),
    "test": _metricas(
        recall=0.560,
        precision=0.167,
        f1=0.257,
        auc_roc=0.843,
        tn=807,
        fp=140,
        fn=22,
        tp=28,
        umbral=0.6898,
    ),
}


def test_tabla_de_metricas_con_coma_decimal_y_positivos():
    texto = generar_informe(PARTICIONES)

    assert "| Partición | Recall | Precisión | F1 | AUC-ROC | Positivos |" in texto
    assert "| train | 0,615 | 0,176 | 0,274 | 0,847 | 161 |" in texto
    assert "| test | 0,560 | 0,167 | 0,257 | 0,843 | 50 |" in texto


def test_muestra_el_umbral_con_cuatro_decimales():
    texto = generar_informe(PARTICIONES)

    assert "Umbral de decisión: **0,6898** (elegido en validación)." in texto


def test_matriz_de_confusion_por_particion():
    texto = generar_informe(PARTICIONES)

    assert "| Partición | TN | FP | FN | TP |" in texto
    assert "| test | 807 | 140 | 22 | 28 |" in texto
    assert "| train | 2612 | 463 | 62 | 99 |" in texto


def test_intervalos_bootstrap_opcionales():
    texto = generar_informe(
        PARTICIONES,
        ic={"test": {"recall": (0.420, 0.698), "precision": (0.111, 0.221)}},
    )

    assert "**Intervalos de confianza (bootstrap, 95 %) en test:**" in texto
    assert "- Recall: [0,420; 0,698]." in texto
    assert "- Precisión: [0,111; 0,221]." in texto


def test_sin_intervalos_no_aparece_la_seccion():
    assert "Intervalos de confianza" not in generar_informe(PARTICIONES)


def test_marca_la_alarma_cuando_la_brecha_supera_cinco_puntos():
    texto = generar_informe(PARTICIONES)

    assert "**Diferencia test - train:**" in texto
    assert "- Recall: -0,055 (alarma: supera los 5 puntos)." in texto
    assert "- Precisión: -0,009 (dentro del margen de 5 puntos)." in texto


def test_no_marca_alarma_dentro_del_margen():
    texto = generar_informe(
        {
            "train": _metricas(recall=0.600),
            "test": _metricas(recall=0.580),
        }
    )

    assert "- Recall: -0,020 (dentro del margen de 5 puntos)." in texto
    assert "alarma" not in texto


def test_sin_train_y_test_no_hay_seccion_de_diferencias():
    texto = generar_informe({"test": _metricas()})

    assert "Diferencia test" not in texto


def test_titulo_opcional():
    texto = generar_informe(PARTICIONES, titulo=None)

    assert not texto.startswith("## ")
    assert "Umbral de decisión:" in texto


def test_error_si_falta_una_metrica():
    with pytest.raises(ValueError, match="missing metrics"):
        generar_informe({"test": {"recall": 0.5}})


def test_error_si_no_hay_particiones():
    with pytest.raises(ValueError, match="At least one partition"):
        generar_informe({})


def test_error_si_una_particion_no_es_un_mapa():
    with pytest.raises(ValueError, match="not a mapping"):
        generar_informe({"test": 0.5})
