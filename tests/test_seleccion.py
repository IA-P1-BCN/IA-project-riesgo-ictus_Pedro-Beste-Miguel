"""Checks the validation-only selection rule and the frozen package of #22."""

import pytest

from src import seleccion
from src.evaluacion import elegir_umbral
from src.paquete import cargar_paquete
from tests.datos_sinteticos import generar_df_sintetico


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


def test_construir_modelo_rechaza_candidatos_desconocidos_y_red_ajustada():
    with pytest.raises(ValueError):
        seleccion.construir_modelo("no_existe", 42)
    with pytest.raises(NotImplementedError):
        seleccion.construir_modelo("red_ajustada", 42)


def test_paquete_congela_el_umbral_elegido_en_validacion(tmp_path):
    df = generar_df_sintetico(n=300, prop_positivos=0.3)

    resultado = seleccion.construir_paquete(
        df,
        semilla=42,
        nombre="baseline",
        directorio=tmp_path,
        precision_minima=0.05,
    )

    modelo, preprocesador, config = cargar_paquete(tmp_path)
    assert config["umbral"] == pytest.approx(resultado["umbral"])
    assert config["umbral_elegido"] == config["umbral"]
    assert config["particion_umbral"] == "validacion"
    assert config["valido_produccion"] is False
    assert 0 <= config["umbral"] <= 1
    assert modelo is not None and preprocesador is not None


def test_el_umbral_del_paquete_sale_solo_de_validacion(tmp_path):
    df = generar_df_sintetico(n=300, prop_positivos=0.3)

    seleccion.construir_paquete(
        df,
        semilla=42,
        nombre="baseline",
        directorio=tmp_path,
        precision_minima=0.05,
    )

    _, _, config = cargar_paquete(tmp_path)
    from src import datos
    from src.train import PROP_TEST, PROP_VAL

    train, validation, _ = datos.dividir(
        df, semilla=42, prop_val=PROP_VAL, prop_test=PROP_TEST
    )
    # The threshold must match the one the rule gives on the same validation rows.
    from src.preprocesado import TARGET, preprocesar

    X_train, prep = preprocesar(train)
    modelo = seleccion.construir_modelo("baseline", 42)
    modelo.fit(X_train, train[TARGET].to_numpy())
    prob = modelo.predict_proba(prep.transformar(validation))
    esperado = elegir_umbral(validation[TARGET].to_numpy(), prob, 0.05)
    assert config["umbral"] == pytest.approx(esperado)
