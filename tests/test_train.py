"""Checks that training and validation use separate data."""

from pathlib import Path

import numpy as np
import pytest

from src.modelos import RedDensa

from src import train
from src.paquete import cargar_paquete
from src.config import Config
from tests.datos_sinteticos import generar_df_sintetico


class ExampleModel:
    def fit(self, X, y):
        assert len(X) == len(y) == 65
        return self

    def predict_proba(self, X):
        assert len(X) == 15
        return np.full(len(X), 0.4)


def test_train_logs_validation_and_preserves_final_model(tmp_path, monkeypatch):
    data_path = tmp_path / "stroke.csv"
    generar_df_sintetico(n=100, prop_positivos=0.2).to_csv(data_path, index=False)
    config = Config(data_path, tmp_path / "final", tmp_path / "app.db", "uri", "exp", 42)

    umbrales = []

    def evaluate(y, probabilities, umbral):
        assert len(y) == len(probabilities) == 15
        umbrales.append(umbral)
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0, "auc_roc": 0.5}

    def log_run(uri, name, params, metrics, package):
        assert (uri, name) == ("uri", "exp")
        assert params["particion"] == "validacion"
        assert params["umbral_elegido"] == umbrales[1]
        assert params["valido_produccion"] is False
        assert params["motivo_no_valido"] == train.MOTIVO_NO_VALIDO
        assert metrics["recall"] == 0.0
        assert metrics["recall_umbral_elegido"] == 0.0
        assert metrics["auc_roc_umbral_elegido"] == 0.5
        _, _, metadata = cargar_paquete(package)
        assert metadata["umbral"] == 0.5
        assert metadata["valido_produccion"] is False
        assert "ADR-001" in metadata["motivo_no_valido"]
        return "run-1"

    monkeypatch.setattr(train, "evaluar", evaluate)
    monkeypatch.setattr(train, "registrar_run", log_run)
    assert train.entrenar(config, "example", lambda seed: ExampleModel()) == "run-1"
    assert not config.model_dir.exists()


def make_small_keras(seed):
    return RedDensa(hidden_units=(4,), epochs=2, random_seed=seed)


@pytest.mark.parametrize("model_name", ["baseline", "tests.test_train:make_small_keras"])
def test_cli_creates_a_validation_run(tmp_path, monkeypatch, capsys, model_name):
    from mlflow import MlflowClient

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
        "MLFLOW_EXPERIMENT_NAME": "training-test",
        "RANDOM_SEED": 42,
    }
    for key in variables:
        monkeypatch.delenv(key, raising=False)
    env_path.write_text("".join(f"{key}={value}\n" for key, value in variables.items()))
    try:
        assert train.main(["--modelo", model_name, "--config", str(env_path)]) == 0
    finally:
        for key in variables:
            monkeypatch.delenv(key, raising=False)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("training-test")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["particion"] == "validacion"
    assert {"recall", "precision", "f1", "auc_roc"} <= run.data.metrics.keys()
    assert sum(run.data.metrics[key] for key in ("tn", "fp", "fn", "tp")) == 15
    assert [artifact.path for artifact in client.list_artifacts(run.info.run_id, "modelo")] == [
        "modelo/paquete.zip"
    ]
    download = tmp_path / "download"
    download.mkdir()
    package_path = Path(client.download_artifacts(run.info.run_id, "modelo/paquete.zip", str(download)))
    model, preprocessor, metadata = cargar_paquete(package_path.parent)
    inputs = generar_df_sintetico(n=2)
    assert np.isfinite(model.predict_proba(preprocessor.transformar(inputs))).all()
    assert metadata["metricas"]["recall"] == run.data.metrics["recall"]
    assert run.info.run_id in capsys.readouterr().out
