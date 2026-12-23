"""Schema upgrades: old databases must keep their data and start normally."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Column, Integer, MetaData, String, Table

from croppulse_api import check, simulator
from croppulse_api.db import Base, make_engine
from croppulse_api.main import create_app
from croppulse_api.migrations import SchemaError, migrate, schema_diff

LEGACY = Path(__file__).with_name("legacy_schema.sql").read_text(encoding="utf-8")
TS = "2026-12-22 10:00:00.000000"


@pytest.fixture
def legacy_db(app_env):
    path = app_env / "data" / "croppulse.db"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as c:
        c.executescript(LEGACY)
        c.execute("INSERT INTO sim_plots VALUES ('gh-a', 'high_humidity', 7, 2, ?)", (TS,))
        c.execute("INSERT INTO devices VALUES ('d1', 'gh-a', 'device', 'Node', ?)", (TS,))
        c.execute("INSERT INTO readings VALUES (1, 'gh-a', 'd1', 'device', 'e1', ?, ?, 24.5, 66.0, 41.0, NULL)", (TS, TS))
        c.commit()
    return path


def rows(path, sql):
    with closing(sqlite3.connect(path)) as c:
        return c.execute(sql).fetchall()


def diff_of(path):
    with closing(sqlite3.connect(path)) as c:
        return schema_diff(c, Base.metadata)


def backups(path):
    return sorted((path.parent / "backups").glob("*.db"))


def database_check(path):
    rep = check.Report()
    check.check_database(rep, path)
    return rep.rows[0][0], rep.rows[0][2]


def test_legacy_drift_is_detected_and_upgradable(legacy_db):
    diff = diff_of(legacy_db)
    assert "sim_plots.scenario_step" in diff.missing_columns
    assert not diff.incompatible


def test_legacy_database_starts_and_keeps_data(legacy_db):
    readings = rows(legacy_db, "SELECT * FROM readings")
    with TestClient(create_app()) as c:
        assert c.get("/api/health").status_code == 200
        assert rows(legacy_db, "SELECT scenario, step, session, scenario_step FROM sim_plots WHERE plot_id='gh-a'") \
            == [("high_humidity", 7, 2, 0)]
        assert simulator.tick(c.app.state.cp) > 0
    assert rows(legacy_db, "SELECT * FROM readings WHERE id=1") == readings
    diff = diff_of(legacy_db)
    assert not diff.pending and not diff.incompatible
    # The backup is the untouched original.
    [saved] = backups(legacy_db)
    assert "sim_plots.scenario_step" in diff_of(saved).missing_columns
    assert rows(saved, "SELECT * FROM readings") == readings


def test_migration_is_idempotent(legacy_db):
    assert migrate(legacy_db, Base.metadata) is not None
    schema = rows(legacy_db, "SELECT name, sql FROM sqlite_master ORDER BY name")
    assert migrate(legacy_db, Base.metadata) is None
    assert rows(legacy_db, "SELECT name, sql FROM sqlite_master ORDER BY name") == schema
    assert len(backups(legacy_db)) == 1


def test_fresh_database_matches_models_without_backup(tmp_path):
    path = tmp_path / "new" / "croppulse.db"
    make_engine(path).dispose()
    diff = diff_of(path)
    assert not diff.pending and not diff.incompatible
    assert not backups(path)


def test_missing_table_and_index_are_restored(legacy_db):
    with closing(sqlite3.connect(legacy_db)) as c:
        c.executescript("DROP TABLE comparisons; DROP INDEX ix_readings_ts;")
    migrate(legacy_db, Base.metadata)
    diff = diff_of(legacy_db)
    assert not diff.pending and not diff.incompatible


def test_failed_migration_rolls_back(legacy_db, monkeypatch):
    from croppulse_api import migrations

    real = migrations._apply

    def fail_after(*args):
        real(*args)
        raise RuntimeError("boom")

    monkeypatch.setattr(migrations, "_apply", fail_after)
    with pytest.raises(RuntimeError, match="boom"):
        migrate(legacy_db, Base.metadata)
    assert "sim_plots.scenario_step" in diff_of(legacy_db).missing_columns


def test_unsafe_change_is_refused_untouched(tmp_path):
    path = tmp_path / "x.db"
    with closing(sqlite3.connect(path)) as c:
        c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT)")
    md = MetaData()
    Table("t", md, Column("id", Integer, primary_key=True), Column("a", Integer), Column("b", String, nullable=False))
    with pytest.raises(SchemaError) as err:
        migrate(path, md)
    assert "t.a: type is TEXT" in str(err.value) and "t.b: required column missing" in str(err.value)
    assert [r[1] for r in rows(path, "PRAGMA table_info(t)")] == ["id", "a"]


def test_preflight_reports_real_database_without_changing_it(legacy_db):
    status, detail = database_check(legacy_db)
    assert status == "WARN" and "sim_plots.scenario_step" in detail
    assert "sim_plots.scenario_step" in diff_of(legacy_db).missing_columns
    assert not backups(legacy_db)

    migrate(legacy_db, Base.metadata)
    assert database_check(legacy_db)[0] == "PASS"

    with closing(sqlite3.connect(legacy_db)) as c:
        c.execute("DROP TABLE sim_plots")
        c.execute("CREATE TABLE sim_plots (plot_id INTEGER PRIMARY KEY)")
    status, detail = database_check(legacy_db)
    assert status == "FAIL" and "sim_plots" in detail


def test_preflight_demo_path_ignores_configured_database(legacy_db, monkeypatch):
    monkeypatch.setenv("CROPPULSE_DB", str(legacy_db))
    before = legacy_db.read_bytes()
    check.check_server(check.Report(), check.load_settings_root(), legacy_db.parent.parent / "artifacts")
    assert legacy_db.read_bytes() == before
