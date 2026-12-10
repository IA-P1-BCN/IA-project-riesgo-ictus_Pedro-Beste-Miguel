"""Checks that training and validation use separate data."""

import numpy as np

from src import train
from src.paquete import cargar_paquete
from src.config import Config
from tests.datos_sinteticos import generar_df_sintetico


class ExampleModel:
    def fit(self, X, y):
        assert len(X) == len(y) == 60
        return self

    def predict_proba(self, X):
        assert len(X) == 20
        return np.full(len(X), 0.4)


def test_train_logs_validation_and_preserves_final_model(tmp_path, monkeypatch):
    data_path = tmp_path / "stroke.csv"
    generar_df_sintetico(n=100, prop_positivos=0.2).to_csv(data_path, index=False)
    config = Config(data_path, tmp_path / "final", tmp_path / "app.db", "uri", "exp", 42)

    def evaluate(y, probabilities, umbral):
        assert len(y) == len(probabilities) == 20
        assert umbral == 0.5
        return {"recall": 0.0}

    def log_run(uri, name, params, metrics, package):
        assert (uri, name) == ("uri", "exp")
        assert params["particion"] == "validacion"
        assert metrics == {"recall": 0.0}
        _, _, metadata = cargar_paquete(package)
        assert metadata["umbral"] == 0.5
        return "run-1"

    monkeypatch.setattr(train, "evaluar", evaluate)
    monkeypatch.setattr(train, "registrar_run", log_run)
    assert train.entrenar(config, "example", lambda seed: ExampleModel()) == "run-1"
    assert not config.model_dir.exists()


def make_example(seed):
    assert seed == 42
    return ExampleModel()


def test_cli_creates_a_validation_run(tmp_path, monkeypatch, capsys):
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
    monkeypatch.setattr(train, "evaluar", lambda y, probabilities, umbral: {"recall": 0.0})
    try:
        assert train.main(["--modelo", "tests.test_train:make_example", "--config", str(env_path)]) == 0
    finally:
        for key in variables:
            monkeypatch.delenv(key, raising=False)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("training-test")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["particion"] == "validacion"
    assert run.data.metrics == {"recall": 0.0}
    assert [artifact.path for artifact in client.list_artifacts(run.info.run_id, "modelo")] == [
        "modelo/paquete.zip"
    ]
    assert run.info.run_id in capsys.readouterr().out
