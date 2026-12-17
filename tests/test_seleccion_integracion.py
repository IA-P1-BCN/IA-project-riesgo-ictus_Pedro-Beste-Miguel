"""Integration test of the selection script with a temporary MLflow tracking store.

The six candidates are registered with the real ``entrenar`` (same split, same
package and same MLflow logging as ``src.train``), using a fast logistic model
as stand-in for every candidate. Because all six are identical, the winner is
settled by the simplicity order. The point is to check the plumbing: run
filtering by seed, package rewrite, check against MLflow, and publication.
"""

import json
from pathlib import Path

import pytest
from mlflow import MlflowClient

from src import datos, seleccion
from src.config import Config
from src.evaluacion import elegir_umbral
from src.modelos import RegresionLogisticaRiesgo
from src.paquete import cargar_paquete
from src.preprocesado import TARGET
from src.train import PROP_TEST, PROP_VAL, entrenar
from tests.datos_sinteticos import generar_df_sintetico

SEMILLA = 42
EXPERIMENTO = "ictus_test"


def _fabrica(semilla: int) -> RegresionLogisticaRiesgo:
    return RegresionLogisticaRiesgo(semilla=semilla)


def _config(tmp_path: Path, semilla: int) -> Config:
    return Config(
        data_path=tmp_path / "datos.csv",
        model_dir=tmp_path / "modelos",
        database_path=tmp_path / "app.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'tracking.db'}",
        mlflow_experiment_name=EXPERIMENTO,
        random_seed=semilla,
    )


def _registrar_ajuste_falso(config: Config, tmp_path: Path, run_base_id: str) -> None:
    """Log a tuning parent run that copies a training run, as ``red_ajustada``."""
    client = MlflowClient(tracking_uri=config.mlflow_tracking_uri)
    experiment = client.get_experiment_by_name(f"{EXPERIMENTO}_tuning")
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(f"{EXPERIMENTO}_tuning")
    )
    base = client.get_run(run_base_id)
    run_id = client.create_run(
        experiment_id, tags={"fase": "ajuste_hiperparametros"}
    ).info.run_id
    for nombre, valor in base.data.params.items():
        client.log_param(run_id, nombre, "red_ajustada" if nombre == "modelo" else valor)
    for nombre, valor in base.data.metrics.items():
        client.log_metric(run_id, nombre, valor)
    descarga = client.download_artifacts(run_base_id, "modelo/paquete.zip", str(tmp_path / "copia"))
    client.log_artifact(run_id, descarga, artifact_path="modelo")
    client.set_terminated(run_id)


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    """Dataset, six candidate runs for seed 42 and the environment used by ``main``."""
    config = _config(tmp_path, SEMILLA)
    df = generar_df_sintetico(n=300, prop_positivos=0.3)
    df.to_csv(config.data_path, index=False)

    nombres = [
        "baseline",
        "src.experimentos:red_pequena",
        "keras",
        "src.experimentos:red_regularizada",
        "src.experimentos:red_sin_pesos",
    ]
    for nombre in nombres:
        entrenar(config, nombre, _fabrica)
    client = MlflowClient(tracking_uri=config.mlflow_tracking_uri)
    experimento = client.get_experiment_by_name(EXPERIMENTO)
    base = client.search_runs(
        [experimento.experiment_id], filter_string="params.modelo = 'baseline'"
    )[0]
    _registrar_ajuste_falso(config, tmp_path, base.info.run_id)

    env_file = tmp_path / ".env"
    valores = {
        "DATA_PATH": str(config.data_path),
        "MODEL_DIR": str(config.model_dir),
        "DATABASE_PATH": str(config.database_path),
        "MLFLOW_TRACKING_URI": config.mlflow_tracking_uri,
        "MLFLOW_EXPERIMENT_NAME": EXPERIMENTO,
        "RANDOM_SEED": str(SEMILLA),
    }
    for clave, valor in valores.items():
        monkeypatch.setenv(clave, valor)
    env_file.write_text(
        "\n".join(f'{clave}="{valor}"' for clave, valor in valores.items()), encoding="utf-8"
    )
    return config, df, env_file


def test_leer_candidatos_exige_los_seis_y_filtra_por_semilla(entorno):
    config, _, _ = entorno

    candidatos = seleccion.leer_candidatos_mlflow(
        config.mlflow_tracking_uri, EXPERIMENTO, f"{EXPERIMENTO}_tuning", SEMILLA
    )

    assert set(candidatos) == set(seleccion.ORDEN_SIMPLICIDAD)
    with pytest.raises(ValueError, match="Faltan candidatos"):
        seleccion.leer_candidatos_mlflow(
            config.mlflow_tracking_uri, EXPERIMENTO, f"{EXPERIMENTO}_tuning", 7
        )


def test_un_rerun_con_otra_semilla_no_cambia_la_comparacion(entorno):
    config, df, _ = entorno
    antes = seleccion.leer_candidatos_mlflow(
        config.mlflow_tracking_uri, EXPERIMENTO, f"{EXPERIMENTO}_tuning", SEMILLA
    )
    # A newer run of "keras" with another seed must be ignored for seed 42.
    otra = _config(config.model_dir.parent, 7)
    entrenar(otra, "keras", _fabrica)

    despues = seleccion.leer_candidatos_mlflow(
        config.mlflow_tracking_uri, EXPERIMENTO, f"{EXPERIMENTO}_tuning", SEMILLA
    )

    assert despues == antes


def test_main_publica_paquete_con_umbral_de_validacion_y_decision(entorno, capsys):
    config, df, env_file = entorno

    assert seleccion.main(["--config", str(env_file)]) == 0

    decision_texto = (config.model_dir / "seleccion.json").read_text(encoding="utf-8")
    assert decision_texto.endswith("\n")
    decision = json.loads(decision_texto)
    assert decision["ganador"] == "baseline"
    assert decision["semilla"] == SEMILLA
    assert decision["valido_produccion"] is False

    modelo, preprocesador, configuracion = cargar_paquete(config.model_dir)
    assert configuracion["umbral"] == pytest.approx(decision["umbral_congelado"])
    assert configuracion["particion_umbral"] == "validacion"

    # The threshold must be the one the rule gives on the validation split alone.
    _, validation, _ = datos.dividir(df, semilla=SEMILLA, prop_val=PROP_VAL, prop_test=PROP_TEST)
    probabilidades = modelo.predict_proba(preprocesador.transformar(validation))
    esperado = elegir_umbral(validation[TARGET].to_numpy(), probabilidades, seleccion.PRECISION_MINIMA)
    assert configuracion["umbral"] == pytest.approx(esperado)
    assert "Ganador: baseline" in capsys.readouterr().out


def test_main_no_toca_modelos_si_falta_un_candidato(tmp_path, monkeypatch):
    config = _config(tmp_path, SEMILLA)
    generar_df_sintetico(n=300, prop_positivos=0.3).to_csv(config.data_path, index=False)
    entrenar(config, "baseline", _fabrica)
    valores = {
        "DATA_PATH": str(config.data_path),
        "MODEL_DIR": str(config.model_dir),
        "DATABASE_PATH": str(config.database_path),
        "MLFLOW_TRACKING_URI": config.mlflow_tracking_uri,
        "MLFLOW_EXPERIMENT_NAME": EXPERIMENTO,
        "RANDOM_SEED": str(SEMILLA),
    }
    for clave, valor in valores.items():
        monkeypatch.setenv(clave, valor)
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(f'{k}="{v}"' for k, v in valores.items()), encoding="utf-8")

    with pytest.raises(SystemExit) as salida:
        seleccion.main(["--config", str(env_file)])

    assert salida.value.code == 1
    assert not (config.model_dir / "paquete.zip").exists()
    assert not (config.model_dir / "seleccion.json").exists()
