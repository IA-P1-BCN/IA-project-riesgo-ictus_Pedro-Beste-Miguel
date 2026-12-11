"""Checks the candidate factories of #18 and their MLflow runs."""

import pytest

from src import experimentos, train
from src.modelos import RedDensa
from src.paquete import cargar_paquete
from tests.datos_sinteticos import generar_df_sintetico

FABRICAS = ["red_pequena", "red_regularizada", "red_sin_pesos"]


@pytest.mark.parametrize("nombre", FABRICAS)
def test_fabrica_devuelve_red_con_la_semilla_recibida(nombre):
    modelo = getattr(experimentos, nombre)(7)

    assert isinstance(modelo, RedDensa)
    assert modelo.random_seed == 7
    assert modelo.model is None


def test_fabrica_red_pequena_tiene_una_capa_oculta():
    assert experimentos.red_pequena(42).hidden_units == (32,)


def test_fabrica_red_regularizada_sube_dropout_y_l2():
    modelo = experimentos.red_regularizada(42)

    assert modelo.dropout == 0.5
    assert modelo.l2 == 1e-3


def test_fabrica_red_sin_pesos_no_usa_class_weight():
    assert experimentos.red_sin_pesos(42).class_weight is None


def test_candidatos_solo_cambian_su_configuracion_respecto_a_la_red_por_defecto():
    defecto = RedDensa(random_seed=42)
    atributos = ("hidden_units", "dropout", "l2", "learning_rate", "epochs", "batch_size", "patience", "class_weight")

    for nombre in FABRICAS:
        modelo = getattr(experimentos, nombre)(42)
        cambiados = [a for a in atributos if getattr(modelo, a) != getattr(defecto, a)]
        assert cambiados, f"{nombre} debe diferir de la red por defecto"


@pytest.mark.parametrize("nombre", FABRICAS)
def test_run_de_candidato_tiene_metricas_comunes_y_no_es_valido_produccion(
    tmp_path, monkeypatch, capsys, nombre
):
    from mlflow import MlflowClient

    # Same budget for every candidate, only for this test: the real factories keep EPOCHS=100.
    monkeypatch.setattr(experimentos, "EPOCHS", 2)
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "stroke.csv"
    generar_df_sintetico(n=100, prop_positivos=0.2).to_csv(data_path, index=False)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    env_path = tmp_path / "training.env"
    variables = {
        "DATA_PATH": data_path,
        "MODEL_DIR": tmp_path / "final",
        "DATABASE_PATH": tmp_path / "app.db",
        "MLFLOW_TRACKING_URI": uri,
        "MLFLOW_EXPERIMENT_NAME": "experimentos-test",
        "RANDOM_SEED": 42,
    }
    for key in variables:
        monkeypatch.delenv(key, raising=False)
    env_path.write_text("".join(f"{key}={value}\n" for key, value in variables.items()))
    try:
        assert train.main(["--modelo", f"src.experimentos:{nombre}", "--config", str(env_path)]) == 0
    finally:
        for key in variables:
            monkeypatch.delenv(key, raising=False)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("experimentos-test")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["modelo"] == f"src.experimentos:{nombre}"
    assert run.data.params["particion"] == "validacion"
    assert run.data.params["valido_produccion"] == "False"
    assert {"recall", "precision", "f1", "auc_roc"} <= run.data.metrics.keys()
    assert sum(run.data.metrics[k] for k in ("tn", "fp", "fn", "tp")) == 15
    assert run.info.run_id in capsys.readouterr().out
