"""Checks the validation-only selection rule of #22."""

import pytest

from src import seleccion


def _m(recall: float, precision: float, auc: float = 0.8) -> dict[str, float]:
    return {"recall": recall, "precision": precision, "f1": 0.0, "auc_roc": auc}


def test_gana_el_de_mayor_recall_entre_los_que_superan_la_precision():
    metricas = {
        "a": _m(0.50, 0.19),  # no supera la precisión mínima
        "b": _m(0.40, 0.25),
        "c": _m(0.45, 0.21),
    }

    assert seleccion.elegir_candidato(metricas) == "c"


def test_precision_exactamente_en_el_minimo_cuenta_como_valida():
    metricas = {"a": _m(0.60, 0.20), "b": _m(0.30, 0.30)}

    assert seleccion.elegir_candidato(metricas) == "a"


def test_desempata_por_auc_y_luego_por_simplicidad():
    metricas = {
        "keras": _m(0.40, 0.25, auc=0.81),
        "baseline": _m(0.40, 0.25, auc=0.80),
        "src.experimentos:red_pequena": _m(0.40, 0.25, auc=0.81),
    }

    assert seleccion.elegir_candidato(metricas) == "src.experimentos:red_pequena"

    empate_total = {"keras": _m(0.40, 0.25, 0.81), "baseline": _m(0.40, 0.25, 0.81)}
    assert seleccion.elegir_candidato(empate_total) == "baseline"


def test_rechaza_si_ningun_candidato_alcanza_la_precision_minima():
    with pytest.raises(ValueError):
        seleccion.elegir_candidato({"a": _m(0.5, 0.10), "b": _m(0.4, 0.15)})


def test_empate_no_resuelto_por_el_orden_lanza_error():
    metricas = {"x": _m(0.4, 0.25), "y": _m(0.4, 0.25)}

    with pytest.raises(ValueError):
        seleccion.elegir_candidato(metricas, orden_simplicidad=("z",))


def test_verificar_contra_mlflow_acepta_coincidencia_exacta():
    metricas = {"recall": 0.5, "precision": 0.2, "f1": 0.3, "auc_roc": 0.8}
    esperado = {**metricas, "umbral": 0.4}

    seleccion.verificar_contra_mlflow({"metricas_validacion": metricas, "umbral": 0.4}, esperado)


def test_verificar_contra_mlflow_rechaza_umbral_distinto():
    metricas = {"recall": 0.5, "precision": 0.2, "f1": 0.3, "auc_roc": 0.8}
    esperado = {**metricas, "umbral": 0.4}

    with pytest.raises(ValueError, match="umbral"):
        seleccion.verificar_contra_mlflow(
            {"metricas_validacion": metricas, "umbral": 0.41}, esperado
        )
