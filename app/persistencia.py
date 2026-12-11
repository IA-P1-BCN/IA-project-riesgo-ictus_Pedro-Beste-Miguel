"""Store patient inputs and prediction results in a local SQLite database."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def guardar_prediccion(
    database_path: Path,
    entrada: Mapping[str, object],
    prediccion: int,
    probabilidad: float,
) -> int:
    """Save one prediction and return its row ID.

    Pass the configured database path, binary prediction and probability of
    class 1. Input values must be native JSON-compatible Python types.
    Convert NumPy scalars to native values and use None for blank fields.
    NaN and infinity are rejected.
    """
    payload = json.dumps(dict(entrada), ensure_ascii=False, allow_nan=False)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predicciones (
                id INTEGER PRIMARY KEY,
                entrada_json TEXT NOT NULL,
                prediccion INTEGER NOT NULL CHECK (prediccion IN (0, 1)),
                probabilidad REAL NOT NULL CHECK (probabilidad BETWEEN 0 AND 1),
                creada_en TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )
            """
        )
        cursor = connection.execute(
            "INSERT INTO predicciones (entrada_json, prediccion, probabilidad) VALUES (?, ?, ?)",
            (payload, prediccion, probabilidad),
        )
        row_id = cursor.lastrowid
        if row_id is None:
            raise RuntimeError("SQLite did not return a prediction row ID.")
        return row_id
