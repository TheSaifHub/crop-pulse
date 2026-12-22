"""Shared pytest fixtures.

Fixture-based tests (default) use temporary directories and tiny synthetic
models. Tests marked ``real_model`` use the checkpoint produced by
``prepare.ps1`` and are skipped when it is absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """Isolated data/artifact directories for one test."""
    monkeypatch.setenv("CROPPULSE_ROOT", str(REPO))
    monkeypatch.setenv("CROPPULSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CROPPULSE_ARTIFACTS", str(tmp_path / "artifacts"))
    monkeypatch.setenv("CROPPULSE_SIMULATOR", "0")
    monkeypatch.setenv("CROPPULSE_PROFILE", "quick")
    return tmp_path


@pytest.fixture
def client(app_env):
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        yield c


def real_artifacts_dir(profile: str = "quick") -> Path:
    return Path(os.environ.get("CROPPULSE_REAL_ARTIFACTS", REPO / "artifacts" / profile))
