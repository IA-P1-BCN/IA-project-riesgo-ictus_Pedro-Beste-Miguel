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


def test_anidado_devuelve_un_resultado_por_pliegue_externo():
    resultado = vc.validar_cruzado_anidado(_df(), semilla=42, n_splits=3, n_splits_internos=2)

    assert resultado["n_splits"] == 3
    assert resultado["n_splits_internos"] == 2
    assert len(resultado["pliegues"]) == 3
    for pliegue in resultado["pliegues"]:
        assert pliegue["n_train"] > 0
        assert pliegue["n_val"] > 0
        assert pliegue["positivos"] > 0
        assert 0 <= pliegue["umbral"] <= 1
        assert {"recall", "precision", "f1", "auc_roc", "tn", "fp", "fn", "tp"} <= pliegue.keys()

    assert set(resultado["resumen"]) == set(vc.RESUMEN_CLAVES)
    for resumen in resultado["resumen"].values():
        assert resumen["desviacion"] >= 0
        assert np.isfinite(resumen["media"])


def test_anidado_usa_el_mismo_desarrollo_que_la_cv_simple():
    df = _df()
    simple = vc.validar_cruzado(df, semilla=42, n_splits=3)
    anidado = vc.validar_cruzado_anidado(df, semilla=42, n_splits=3, n_splits_internos=2)

    assert anidado["filas_desarrollo"] == simple["filas_desarrollo"]
    assert anidado["positivos_desarrollo"] == simple["positivos_desarrollo"]
    assert [pliegue["n_val"] for pliegue in anidado["pliegues"]] == [
        pliegue["n_val"] for pliegue in simple["pliegues"]
    ]


def test_anidado_solo_cambia_el_umbral_respecto_a_la_cv_simple():
    df = _df()
    simple = vc.validar_cruzado(df, semilla=42, n_splits=3)
    anidado = vc.validar_cruzado_anidado(df, semilla=42, n_splits=3, n_splits_internos=2)

    # Ambos usan el mismo StratifiedKFold externo (n_splits y semilla), así que
    # los pliegues y el modelo externo son idénticos. La AUC solo depende del
    # ranking, no del umbral; si cambiara la partición externa, esta igualdad
    # dejaría de ser un invariante.
    assert [pliegue["auc_roc"] for pliegue in anidado["pliegues"]] == [
        pliegue["auc_roc"] for pliegue in simple["pliegues"]
    ]


def test_anidado_es_reproducible_con_la_misma_semilla():
    primero = vc.validar_cruzado_anidado(_df(), semilla=7, n_splits=3, n_splits_internos=2)
    segundo = vc.validar_cruzado_anidado(_df(), semilla=7, n_splits=3, n_splits_internos=2)

    assert [pliegue["umbral"] for pliegue in primero["pliegues"]] == [
        pliegue["umbral"] for pliegue in segundo["pliegues"]
    ]


def test_anidado_ajusta_un_preprocesador_por_pliegue_interno_y_externo(monkeypatch):
    llamadas: list[int] = []
    original = vc.preprocesar

    def espia(df, preprocesador=None):
        llamadas.append(len(df))
        return original(df, preprocesador)

    monkeypatch.setattr(vc, "preprocesar", espia)
    resultado = vc.validar_cruzado_anidado(_df(), semilla=42, n_splits=3, n_splits_internos=2)

    # Dos ajustes internos y uno externo por cada pliegue externo.
    assert len(llamadas) == 3 * (2 + 1)
    # Ningún ajuste ve el desarrollo completo ni el pliegue externo de evaluación.
    assert all(filas < resultado["filas_desarrollo"] for filas in llamadas)


def test_anidado_elige_el_umbral_con_predicciones_fuera_de_pliegue(monkeypatch):
    tamanos: list[tuple[int, int]] = []
    original = vc.elegir_umbral

    def espia(y_true, y_prob, precision_minima):
        tamanos.append((len(y_true), len(y_prob)))
        return original(y_true, y_prob, precision_minima)

    monkeypatch.setattr(vc, "elegir_umbral", espia)
    resultado = vc.validar_cruzado_anidado(_df(), semilla=42, n_splits=3, n_splits_internos=3)

    # Las predicciones fuera de pliegue cubren todo el train externo, no solo
    # las filas de validación externa donde luego se evalúa el umbral.
    assert len(tamanos) == 3
    for (n_true, n_prob), pliegue in zip(tamanos, resultado["pliegues"]):
        assert n_true == n_prob == pliegue["n_train"]


def test_anidado_evalua_el_pliegue_externo_con_el_umbral_interno(monkeypatch):
    monkeypatch.setattr(vc, "elegir_umbral", lambda *args, **kwargs: 0.37)
    umbrales: list[float] = []
    original = vc.evaluar

    def espia(y_true, y_prob, umbral):
        umbrales.append(umbral)
        return original(y_true, y_prob, umbral)

    monkeypatch.setattr(vc, "evaluar", espia)
    resultado = vc.validar_cruzado_anidado(_df(), semilla=42, n_splits=3, n_splits_internos=2)

    assert umbrales == [0.37, 0.37, 0.37]
    assert [pliegue["umbral"] for pliegue in resultado["pliegues"]] == [0.37, 0.37, 0.37]


def test_anidado_rechaza_menos_de_dos_pliegues_internos():
    with pytest.raises(ValueError, match="n_splits_internos"):
        vc.validar_cruzado_anidado(_df(), semilla=42, n_splits=3, n_splits_internos=1)


def test_anidado_rechaza_desarrollo_insuficiente_para_los_pliegues_internos():
    df = generar_df_sintetico(n=100, prop_positivos=0.2, semilla=3)
    df["stroke"] = 0
    df.loc[df.index[:4], "stroke"] = 1

    # El desarrollo conserva tres positivos: da para tres pliegues externos,
    # pero cada train externo deja menos de tres para los internos.
    with pytest.raises(ValueError, match="n_splits_internos"):
        vc.validar_cruzado_anidado(df, semilla=42, n_splits=3, n_splits_internos=3)


def test_cli_rechaza_pliegues_internos_sin_anidado(capsys):
    with pytest.raises(SystemExit) as error:
        vc.main(["--pliegues-internos", "2"])

    assert error.value.code == 2
    assert "--pliegues-internos solo se puede usar con --anidado" in capsys.readouterr().err


def test_cli_anidado_imprime_la_cabecera_correspondiente(tmp_path, monkeypatch, capsys):
    data_path = tmp_path / "stroke.csv"
    _df(n=200).to_csv(data_path, index=False)
    env_path = tmp_path / "review.env"
    variables = {
        "DATA_PATH": data_path,
        "MODEL_DIR": tmp_path / "modelos",
        "DATABASE_PATH": tmp_path / "app.db",
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'tracking.db'}",
        "MLFLOW_EXPERIMENT_NAME": "review",
        "RANDOM_SEED": 42,
    }
    for key in variables:
        monkeypatch.delenv(key, raising=False)
    env_path.write_text("".join(f"{key}={value}\n" for key, value in variables.items()))
    try:
        codigo = vc.main(
            ["--config", str(env_path), "--anidado", "--n-splits", "3", "--pliegues-internos", "2"]
        )
    finally:
        for key in variables:
            monkeypatch.delenv(key, raising=False)

    assert codigo == 0
    salida = capsys.readouterr().out
    assert "Validacion cruzada anidada del baseline: 3 pliegues externos y 2 internos" in salida

