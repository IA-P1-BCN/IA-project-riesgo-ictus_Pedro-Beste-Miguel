"""Tests del script de dailies: ventana horaria, validación del token y llamada a gh."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from scripts import dailies


@pytest.mark.parametrize(
    ("hora", "esperada"),
    [
        (0, "close_previous"),
        (8, "close_previous"),
        (9, "create"),
        (19, "create"),
        (20, "done"),
        (23, "done"),
    ],
)
def test_decide_action_respeta_la_ventana(hora, esperada):
    assert dailies.decide_action(hora) == esperada


def test_decide_action_limites_de_la_ventana_de_creacion():
    # 08:59 cierra el de ayer; 09:00 ya crea; 19:59 sigue creando; 20:00 cierra hoy.
    assert dailies.decide_action(8) == "close_previous"
    assert dailies.decide_action(9) == "create"
    assert dailies.decide_action(19) == "create"
    assert dailies.decide_action(20) == "done"


@pytest.mark.parametrize("valor", ["abc123", "  abc123  ", "abc123\n", "\tabc123\r\n"])
def test_sanear_token_quita_espacios_de_los_extremos(valor):
    assert dailies.sanear_token(valor) == "abc123"


@pytest.mark.parametrize("valor", [None, "", "   ", "\n"])
def test_sanear_token_rechaza_vacio(valor):
    with pytest.raises(RuntimeError, match="PROJECTS_TOKEN"):
        dailies.sanear_token(valor)


@pytest.mark.parametrize("valor", ["abc 123", "abc\n123", "abc\t123"])
def test_sanear_token_rechaza_espacios_internos(valor):
    with pytest.raises(RuntimeError, match="PROJECTS_TOKEN"):
        dailies.sanear_token(valor)


def test_run_graphql_pasa_el_token_saneado_a_gh(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "  abc123\n")
    capturado = {}

    def falso_run(cmd, **kwargs):
        capturado["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout='{"data": {"ok": true}}', stderr="")

    monkeypatch.setattr(dailies.subprocess, "run", falso_run)

    assert dailies.run_graphql("query { viewer { login } }") == {"ok": True}
    assert capturado["env"]["GH_TOKEN"] == "abc123"


def test_run_graphql_falla_claro_sin_llamar_a_gh(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "abc 123")

    def no_debe_llamarse(*args, **kwargs):
        raise AssertionError("gh no debería ejecutarse con un token inválido")

    monkeypatch.setattr(dailies.subprocess, "run", no_debe_llamarse)

    with pytest.raises(RuntimeError, match="PROJECTS_TOKEN"):
        dailies.run_graphql("query { viewer { login } }")


def test_run_graphql_propaga_fallo_de_gh(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "abc123")
    monkeypatch.setattr(
        dailies.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="HTTP 401"),
    )

    with pytest.raises(RuntimeError, match="HTTP 401"):
        dailies.run_graphql("query { viewer { login } }")


def test_main_auto_a_las_0_cierra_el_dia_anterior(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    llamadas = []
    monkeypatch.setattr(
        dailies, "local_now", lambda: datetime(2026, 12, 11, 0, 30, tzinfo=ZoneInfo("Europe/Madrid"))
    )
    monkeypatch.setattr(dailies, "close_daily", lambda fecha: llamadas.append(("close", fecha)))
    monkeypatch.setattr(dailies, "create_daily", lambda fecha: llamadas.append(("create", fecha)))

    assert dailies.main(["--action", "auto"]) == 0
    assert llamadas == [("close", "10/12/2026")]


def test_main_auto_a_las_9_crea_el_de_hoy(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    llamadas = []
    monkeypatch.setattr(
        dailies, "local_now", lambda: datetime(2026, 12, 11, 9, 5, tzinfo=ZoneInfo("Europe/Madrid"))
    )
    monkeypatch.setattr(dailies, "close_daily", lambda fecha: llamadas.append(("close", fecha)))
    monkeypatch.setattr(dailies, "create_daily", lambda fecha: llamadas.append(("create", fecha)))

    assert dailies.main([]) == 0
    assert llamadas == [("create", "11/12/2026")]
