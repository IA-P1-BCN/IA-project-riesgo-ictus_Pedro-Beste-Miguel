"""Tests for local prediction storage."""

import json
import sqlite3

import pytest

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
    assert isinstance(first_id, int) and isinstance(second_id, int)
    assert first_id != second_id
    assert all(row[4].endswith("Z") for row in rows)


@pytest.mark.parametrize(("prediction", "probability"), [(2, 0.5), (1, 1.5)])
def test_rechaza_prediccion_o_probabilidad_invalida(tmp_path, prediction, probability):
    with pytest.raises(sqlite3.IntegrityError):
        guardar_prediccion(tmp_path / "predicciones.db", {}, prediction, probability)


@pytest.mark.parametrize("valor", [float("nan"), float("inf"), float("-inf")])
def test_rechaza_valores_no_finitos_en_la_entrada(tmp_path, valor):
    path = tmp_path / "predicciones.db"
    with pytest.raises(ValueError):
        guardar_prediccion(path, {"bmi": valor}, 0, 0.5)
    assert not path.exists()


def test_falla_si_el_directorio_de_la_bd_es_un_archivo(tmp_path):
    archivo = tmp_path / "archivo"
    archivo.write_text("no es un directorio", encoding="utf-8")

    with pytest.raises(OSError):
        guardar_prediccion(archivo / "predicciones.db", {}, 0, 0.5)
