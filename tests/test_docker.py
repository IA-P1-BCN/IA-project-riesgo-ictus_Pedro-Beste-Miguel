"""Smoke tests of the Docker image (RF-15, #24).

Builds the image, starts a container with dummy configuration passed through
``docker run -e`` and waits until the HEALTHCHECK reports ``healthy``. A second
test checks that the model package loads inside the image. Both tests are
marked ``docker`` and excluded from the default suite (pytest.ini); run them
with ``pytest -m docker``. They are skipped when the Docker daemon is not
reachable.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.docker

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "riesgo-ictus-test"
TIMEOUT_SEGUNDOS = 180

# Valores ficticios: la app solo necesita que existan; no se usan secretos.
VARIABLES_FICTICIAS = {
    "DATA_PATH": "data/stroke_dataset.csv",
    "MODEL_DIR": "modelos",
    "DATABASE_PATH": "data/predicciones.db",
    "MLFLOW_TRACKING_URI": "sqlite:///mlflow.db",
    "MLFLOW_EXPERIMENT_NAME": "dummy",
    "RANDOM_SEED": "42",
}


def _docker(*args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    """Run a docker command and return the completed process (no exception on failure).

    Output is decoded as UTF-8 with replacement: ``docker build`` can emit bytes
    that the Windows locale (cp1252) cannot decode, which would leave stdout as None.
    """
    return subprocess.run(
        ["docker", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _detalle(resultado: subprocess.CompletedProcess) -> str:
    """Return stdout and stderr of a finished docker command, for assertion messages."""
    return f"stdout:\n{resultado.stdout}\nstderr:\n{resultado.stderr}"


def _docker_disponible() -> bool:
    """Return True if the docker CLI exists and the daemon answers."""
    if shutil.which("docker") is None:
        return False
    try:
        return _docker("info", "--format", "{{.ServerVersion}}", timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.fixture(autouse=True)
def requiere_docker():
    """Skip the test when Docker is missing. Runs only for selected tests, not deselected ones."""
    if not _docker_disponible():
        pytest.skip("Docker no disponible")


@pytest.fixture(scope="module")
def imagen() -> str:
    """Build the image once for the module and return its tag."""
    construccion = _docker("build", "-t", IMAGE, ".")
    assert construccion.returncode == 0, _detalle(construccion)
    return IMAGE


def test_la_imagen_llega_a_healthy(imagen):
    nombre = f"riesgo-ictus-smoke-{uuid.uuid4().hex[:8]}"
    argumentos = ["run", "-d", "--name", nombre, "-p", "127.0.0.1::8501"]
    for clave, valor in VARIABLES_FICTICIAS.items():
        argumentos += ["-e", f"{clave}={valor}"]
    argumentos.append(imagen)

    try:
        arranque = _docker(*argumentos)
        assert arranque.returncode == 0, _detalle(arranque)

        estado = ""
        inicio = time.monotonic()
        while time.monotonic() - inicio < TIMEOUT_SEGUNDOS:
            # Estado del contenedor y de salud en una sola llamada.
            inspeccion = _docker(
                "inspect",
                "--format",
                "{{.State.Status}}|{{.State.Health.Status}}",
                nombre,
                timeout=30,
            )
            if inspeccion.returncode != 0:
                break
            estado_contenedor, _, estado = inspeccion.stdout.strip().partition("|")
            if estado in {"healthy", "unhealthy"} or estado_contenedor in {"exited", "dead"}:
                break
            time.sleep(5)

        assert estado == "healthy", _detalle(_docker("logs", nombre))
    finally:
        _docker("rm", "-f", nombre, timeout=60)


def test_el_paquete_carga_dentro_de_la_imagen(imagen):
    resultado = _docker(
        "run",
        "--rm",
        imagen,
        "python",
        "-c",
        "from pathlib import Path; from src.paquete import cargar_paquete;"
        "m, p, c = cargar_paquete(Path('modelos')); print(type(m).__name__)",
    )
    assert resultado.returncode == 0, _detalle(resultado)
    assert "RegresionLogisticaRiesgo" in resultado.stdout
