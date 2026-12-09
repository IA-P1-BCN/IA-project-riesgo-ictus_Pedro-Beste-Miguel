"""Project configuration loaded from environment variables and the .env file.

No paths or seeds are hardcoded here: every value comes from ``.env``
(template in ``.env.example``) or from the process environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """Immutable project settings."""

    data_path: Path
    model_dir: Path
    database_path: Path
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    random_seed: int


def _required(name: str) -> str:
    """Return the value of an environment variable or raise if it is missing."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise KeyError(f"Missing required environment variable: {name}")
    return value.strip()


def cargar_config(env_file: Path | None = None) -> Config:
    """Load ``.env`` (if present) and return the project configuration.

    Args:
        env_file: Optional path to an env file. Defaults to ``<root>/.env``.

    Returns:
        A ``Config`` instance. Relative paths are resolved against the project root.

    Raises:
        KeyError: If a required variable is missing or empty.
        ValueError: If ``RANDOM_SEED`` is not an integer.
    """
    load_dotenv(env_file or ROOT_DIR / ".env")

    def _ruta(name: str) -> Path:
        ruta = Path(_required(name))
        return ruta if ruta.is_absolute() else ROOT_DIR / ruta

    return Config(
        data_path=_ruta("DATA_PATH"),
        model_dir=_ruta("MODEL_DIR"),
        database_path=_ruta("DATABASE_PATH"),
        mlflow_tracking_uri=_required("MLFLOW_TRACKING_URI"),
        mlflow_experiment_name=_required("MLFLOW_EXPERIMENT_NAME"),
        random_seed=int(_required("RANDOM_SEED")),
    )
