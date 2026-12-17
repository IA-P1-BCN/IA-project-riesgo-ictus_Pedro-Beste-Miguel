"""Integration tests for model packages and local MLflow tracking."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from src.evaluacion import Metricas
from src.paquete import cargar_paquete, guardar_paquete, registrar_run
from src.preprocesado import TARGET, preprocesar
from tests.datos_sinteticos import generar_df_sintetico


class BaselineDePrueba(LogisticRegression):
    """Expose the probability of class 1 using the project interface."""

    def predict_proba(self, X):
        return super().predict_proba(X)[:, 1]


@pytest.fixture
def trained():
    df = generar_df_sintetico(n=100, prop_positivos=0.2)
    X, preprocessor = preprocesar(df)
    model = BaselineDePrueba(random_state=42).fit(X, df[TARGET])
    return df.iloc[[0]].drop(columns=TARGET), model, preprocessor


def test_paquete_reproduce_la_prediccion(trained, tmp_path):
    patient, model, preprocessor = trained
    config = {"umbral": 0.4, "semilla": 42, "modelo": "logistica"}
    path = tmp_path / "modelos"
    guardar_paquete(path, model, preprocessor, config)

    restored_model, restored_processor, restored_config = cargar_paquete(path)
    original = model.predict_proba(preprocessor.transformar(patient))
    restored = restored_model.predict_proba(restored_processor.transformar(patient))
    np.testing.assert_array_equal(original, restored)
    assert restored_config == config

    with pytest.raises(ValueError):
        guardar_paquete(path, model, preprocessor, {"umbral": float("nan")})
    assert cargar_paquete(path)[2] == config


def test_paquete_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_paquete(tmp_path)


def test_paquete_incompleto(tmp_path):
    with ZipFile(tmp_path / "paquete.zip", "w") as archive:
        archive.writestr("config.json", "{}")

    with pytest.raises(FileNotFoundError, match="preprocesador.pkl"):
        cargar_paquete(tmp_path)


def test_registrar_run_guarda_parametros_metricas_y_paquete(trained, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    patient, model, preprocessor = trained
    package_dir = tmp_path / "modelos"
    guardar_paquete(package_dir, model, preprocessor, {"umbral": 0.4})
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    metrics = Metricas(
        recall=0.8, precision=0.5, f1=0.62, auc_roc=0.9, accuracy=0.85,
        tn=77, fp=8, fn=2, tp=8, umbral=0.4,
    )

    run_id = registrar_run(uri, "ictus", {"modelo": "logistica"}, metrics, package_dir)
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params == {"modelo": "logistica"}
    assert run.data.metrics == metrics
    artifact_dir = tmp_path / "download"
    artifact_dir.mkdir()
    downloaded = Path(client.download_artifacts(run_id, "modelo/paquete.zip", str(artifact_dir)))
    restored_model, restored_processor, config = cargar_paquete(downloaded.parent)
    assert config == {"umbral": 0.4}
    np.testing.assert_array_equal(
        restored_model.predict_proba(restored_processor.transformar(patient)),
        model.predict_proba(preprocessor.transformar(patient)),
    )

    next_id = registrar_run(uri, "ictus", {"modelo": "logistica"}, metrics, package_dir)
    assert next_id != run_id
    assert client.get_run(next_id).info.experiment_id == run.info.experiment_id
