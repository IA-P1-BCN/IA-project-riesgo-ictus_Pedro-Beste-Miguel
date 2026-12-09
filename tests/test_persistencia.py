"""Tests for local prediction storage."""

import json
import sqlite3

from app.persistencia import guardar_prediccion


def test_guardar_prediccion_crea_bd_y_conserva_predicciones(tmp_path):
    path = tmp_path / "data" / "predicciones.db"
    first = {"age": 52, "bmi": None, "smoking_status": "Unknown"}
    second = {"age": 64, "bmi": 26.1, "smoking_status": "never smoked"}

    first_id = guardar_prediccion(path, first, 0, 0.18)
    second_id = guardar_prediccion(path, second, 1, 0.82)

    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT id, entrada_json, prediccion, probabilidad, creada_en "
            "FROM predicciones ORDER BY id"
        ).fetchall()

    assert [(row[0], json.loads(row[1]), row[2], row[3]) for row in rows] == [
        (first_id, first, 0, 0.18),
        (second_id, second, 1, 0.82),
    ]
    assert first_id != second_id
    assert all(row[4].endswith("Z") for row in rows)
