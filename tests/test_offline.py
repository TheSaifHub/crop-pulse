"""Offline rehearsal: the demo path must work with outbound network blocked.

pytest itself runs with ``--allow-hosts=127.0.0.1,::1,localhost`` (pytest-socket),
so every test in the suite already fails if it tries to reach the internet.
These tests additionally exercise the preflight's own network guard.
"""
from __future__ import annotations

import socket

import pytest

from croppulse_api import check

from .conftest import real_artifacts_dir
from .fixtures import make_model_artifacts, make_tray


def test_suite_network_is_blocked():
    with pytest.raises(Exception):  # pytest-socket refuses non-loopback hosts
        socket.create_connection(("93.184.216.34", 80), timeout=2)


def test_offline_guard_blocks_external_but_allows_loopback():
    with check.offline() as blocked:
        with pytest.raises(OSError, match="network blocked"):
            socket.create_connection(("93.184.216.34", 443), timeout=2)
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        c = socket.create_connection(srv.getsockname(), timeout=2)  # loopback is fine
        c.close()
        srv.close()
    assert blocked == ["93.184.216.34"]


def test_offline_demo_path_with_fixture_model(app_env):
    art = app_env / "artifacts"
    make_model_artifacts(art, threshold=0.0)
    make_tray(art)
    rep = check.Report()
    with check.offline() as blocked:
        check.check_server(rep, check.load_settings_root(), art)
        check.check_frontend(rep, check.load_settings_root())
    assert not blocked
    statuses = {name: status for status, name, _ in rep.rows}
    assert statuses["End-to-end demo path"] == "PASS", rep.rows
    if (check.load_settings_root() / "frontend" / "dist" / "index.html").exists():
        assert statuses["Offline assets"] == "PASS", rep.rows


@pytest.mark.real_model
def test_offline_preflight_with_real_model(monkeypatch):
    art = real_artifacts_dir("quick")
    if not (art / "models" / "selected.json").exists():
        pytest.skip("no trained quick model")
    monkeypatch.setenv("CROPPULSE_ARTIFACTS", str(art))
    assert check.main(["--profile", "quick"]) == 0
