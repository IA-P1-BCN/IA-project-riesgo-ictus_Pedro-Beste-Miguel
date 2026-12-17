"""Checks the Optuna hyperparameter search of M-03 and its MLflow logging."""

import optuna
import pytest
from mlflow import MlflowClient

from src import tuning
from tests.datos_sinteticos import generar_df_sintetico


def test_sugerir_parametros_respeta_el_espacio():
    study = optuna.create_study()
    trial = study.ask()

    params = tuning.sugerir_parametros(trial)

    assert params["arquitectura"] in tuning.ARQUITECTURAS
    assert params["hidden_units"] == tuning.ARQUITECTURAS[params["arquitectura"]]
    assert tuning.DROPOUT_MIN <= params["dropout"] <= tuning.DROPOUT_MAX
    assert tuning.L2_MIN <= params["l2"] <= tuning.L2_MAX
    assert tuning.LR_MIN <= params["learning_rate"] <= tuning.LR_MAX
    assert params["batch_size"] in tuning.BATCH_SIZES


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_trials": 0},
        {"n_splits": 1},
        {"epochs": 0},
        {"precision_minima": -0.1},
        {"precision_minima": 1.1},
        {"timeout": 0},
    ],
)
def test_ajustar_rechaza_configuracion_invalida(tmp_path, kwargs):
    df = generar_df_sintetico(n=100)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"

    with pytest.raises(ValueError):
        tuning.ajustar_hiperparametros(
            df,
            semilla=42,
            tracking_uri=uri,
            experiment_name="tuning-test",
            **kwargs,
        )


def test_ajuste_registra_el_mejor_trial_y_su_paquete(tmp_path):
    df = generar_df_sintetico(n=300, prop_positivos=0.3)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"

    resultado = tuning.ajustar_hiperparametros(
        df,
        semilla=42,
        n_trials=2,
        n_splits=2,
        epochs=2,
        precision_minima=0.05,
        tracking_uri=uri,
        experiment_name="tuning-test",
        study_name="estudio-test",
    )

    assert resultado["mejor_config"]["arquitectura"] in tuning.ARQUITECTURAS
    assert resultado["filas_test"] > 0
    assert (
        resultado["filas_train"] + resultado["filas_validation"] + resultado["filas_test"]
        == len(df)
    )
    assert 0 <= resultado["umbral_elegido"] <= 1

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("tuning-test")
    runs = client.search_runs([experiment.experiment_id])
    parent = next(run for run in runs if run.data.tags.get("fase") == "ajuste_hiperparametros")
    children = [
        run
        for run in runs
        if run.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    ]

    assert parent.info.run_id == resultado["run_id"]
    assert parent.info.status == "FINISHED"
    assert len(children) == 2
    assert parent.data.params["modelo"] == "red_ajustada"
    assert parent.data.params["valido_produccion"] == "False"
    assert "umbral_elegido" in parent.data.params
    assert {"recall", "precision", "f1", "auc_roc"} <= parent.data.metrics.keys()
    assert {
        "recall_umbral_elegido",
        "precision_umbral_elegido",
        "f1_umbral_elegido",
        "auc_roc_umbral_elegido",
    } <= parent.data.metrics.keys()

    modelo_artifacts = [item.path for item in client.list_artifacts(parent.info.run_id, "modelo")]
    raiz_artifacts = [item.path for item in client.list_artifacts(parent.info.run_id)]
    assert any(path.endswith("paquete.zip") for path in modelo_artifacts)
    assert any(path.endswith("mejor_config.json") for path in raiz_artifacts)

    for child in children:
        assert child.info.status == "FINISHED"
        assert {
            "recall_oof",
            "precision_oof",
            "f1_oof",
            "auc_oof",
            "umbral_oof",
        } <= child.data.metrics.keys()
        assert "arquitectura" in child.data.params
