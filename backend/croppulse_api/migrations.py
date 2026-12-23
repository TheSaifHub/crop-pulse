"""Bring an existing SQLite database up to the current SQLAlchemy models.

``create_all()`` creates missing tables but never alters existing ones, so a
database created by an older version keeps its old columns. ``migrate()`` closes
that gap and runs every time an engine is opened, before anything queries the
database (see ``db.make_engine``).

* The live schema is compared with the models, so running it again is a no-op.
* Only additive changes are applied: missing tables, columns and indexes.
  Nothing is dropped, rewritten or reset.
* An existing database is backed up to ``backups/`` beside it, and the backup is
  verified, before the first change.
* All changes share one transaction: they all apply, or none do.
* Anything that cannot be done safely raises ``SchemaError``. A new required
  column therefore needs a plain default in its model.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, MetaData, Table, UniqueConstraint
from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.schema import CreateIndex, CreateTable

log = logging.getLogger("croppulse.db")
_DIALECT = sqlite_dialect.dialect()


class SchemaError(RuntimeError):
    """The database cannot be used with, or safely upgraded to, the current models."""


@dataclass
class SchemaDiff:
    missing_tables: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)  # "table.column"
    missing_indexes: list[str] = field(default_factory=list)
    incompatible: list[str] = field(default_factory=list)  # cannot be migrated automatically

    @property
    def pending(self) -> list[str]:
        return ([f"table {t}" for t in self.missing_tables] + [f"column {c}" for c in self.missing_columns]
                + [f"index {i}" for i in self.missing_indexes])


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=15)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _tables(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite!_%' ESCAPE '!' ORDER BY name")]


def _affinity(decl: str) -> str:
    """SQLite's column affinity rules (sqlite.org/datatype3.html, section 3.1)."""
    d = decl.upper()
    if "INT" in d:
        return "INTEGER"
    if any(k in d for k in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if not d or "BLOB" in d:
        return "BLOB"
    if any(k in d for k in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def _type(col: Column) -> str:
    return col.type.compile(dialect=_DIALECT)


def _default_literal(col: Column) -> str | None:
    """SQL literal for a plain model default; None if there is none or it is computed."""
    if col.default is None or not col.default.is_scalar:
        return None
    bind = col.type.dialect_impl(_DIALECT).bind_processor(_DIALECT)
    value = bind(col.default.arg) if bind else col.default.arg
    if isinstance(value, (bool, int, float)):
        return repr(int(value) if isinstance(value, bool) else value)
    return "'" + str(value).replace("'", "''") + "'"


def schema_diff(conn: sqlite3.Connection, metadata: MetaData) -> SchemaDiff:
    """Compare every model table with the live schema. Read-only."""
    diff = SchemaDiff()
    existing = set(_tables(conn))
    for table in metadata.sorted_tables:
        if table.name not in existing:
            diff.missing_tables.append(table.name)
        else:
            _diff_table(conn, table, diff)
    return diff


def _diff_table(conn: sqlite3.Connection, table: Table, diff: SchemaDiff) -> None:
    t = _q(table.name)
    live = {name: (decl, bool(notnull), default, pk)
            for _, name, decl, notnull, default, pk in conn.execute(f"PRAGMA table_info({t})")}
    for col in table.columns:
        where = f"{table.name}.{col.name}"
        if col.name not in live:
            if col.primary_key:
                diff.incompatible.append(f"{where}: primary key column missing")
            elif not col.nullable and _default_literal(col) is None:
                diff.incompatible.append(f"{where}: required column missing and its model has no plain default")
            else:
                diff.missing_columns.append(where)
            continue
        decl, notnull, _, _ = live[col.name]
        if _affinity(decl) != _affinity(_type(col)):
            diff.incompatible.append(f"{where}: type is {decl or 'undeclared'}, expected {_type(col)}")
        if notnull and col.nullable:
            diff.incompatible.append(f"{where}: database requires a value but the model allows NULL")
    for name, (_, notnull, default, _) in live.items():
        if name not in table.columns and notnull and default is None:
            diff.incompatible.append(f"{table.name}.{name}: required column unknown to the models")

    live_pk = {n for n, (*_, pk) in live.items() if pk}
    model_pk = {c.name for c in table.primary_key.columns}
    if live_pk != model_pk and model_pk <= live.keys():
        diff.incompatible.append(f"{table.name}: primary key is {sorted(live_pk)}, expected {sorted(model_pk)}")

    indexes, unique_sets = set(), []
    for _, name, unique, _, partial in conn.execute(f"PRAGMA index_list({t})").fetchall():
        indexes.add(name)
        if unique and not partial:
            unique_sets.append({r[2] for r in conn.execute(f"PRAGMA index_info({_q(name)})")})
    diff.missing_indexes += sorted(i.name for i in table.indexes if i.name not in indexes)
    for c in table.constraints:
        if isinstance(c, UniqueConstraint) and {col.name for col in c.columns} not in unique_sets:
            diff.incompatible.append(f"{table.name}: unique constraint {c.name} missing")


def _add_column_sql(col: Column) -> str:
    sql = f"ALTER TABLE {_q(col.table.name)} ADD COLUMN {_q(col.name)} {_type(col)}"
    if not col.nullable:
        sql += f" NOT NULL DEFAULT {_default_literal(col)}"
    for fk in col.foreign_keys:
        sql += f" REFERENCES {_q(fk.column.table.name)} ({_q(fk.column.name)})"
    return sql


def _row_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {t: conn.execute(f"SELECT COUNT(*) FROM {_q(t)}").fetchone()[0] for t in _tables(conn)}


def backup(db_path: Path, backup_dir: Path | None = None) -> Path:
    """Copy the database (including WAL content) and verify the copy."""
    backup_dir = backup_dir or db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = backup_dir / f"{db_path.stem}-{stamp}.db"
    with closing(connect_readonly(db_path)) as src, closing(sqlite3.connect(dest)) as dst:
        src.backup(dst)
        schema = "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
        ok = (dst.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
              and dst.execute(schema).fetchall() == src.execute(schema).fetchall()
              and _row_counts(dst) == _row_counts(src))
    if not ok:
        raise SchemaError(f"Backup {dest} failed verification; the database was not changed")
    return dest


def migrate(db_path: Path, metadata: MetaData) -> Path | None:
    """Create or upgrade the schema. Returns the backup path if existing tables were upgraded."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=15, isolation_level=None)) as conn:
        if not _needs_work(schema_diff(conn, metadata), db_path):
            return None
        # Take the write lock, then look again: another process may have just migrated.
        conn.execute("BEGIN IMMEDIATE")
        try:
            diff = schema_diff(conn, metadata)
            saved = None
            if _needs_work(diff, db_path):
                before = _row_counts(conn)
                saved = backup(db_path) if before else None
                _apply(conn, metadata, diff)
                left = schema_diff(conn, metadata)
                after = _row_counts(conn)
                if left.pending or left.incompatible or any(after.get(t) != n for t, n in before.items()):
                    raise SchemaError(f"Migration of {db_path} did not verify; no changes were made")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    if saved:
        log.warning("Database upgraded (%s). Backup: %s", ", ".join(diff.pending), saved)
    return saved


def _needs_work(diff: SchemaDiff, db_path: Path) -> bool:
    if diff.incompatible:
        raise SchemaError(f"Database {db_path} does not match this version of CropPulse and cannot be upgraded "
                          f"automatically (nothing was changed): " + "; ".join(diff.incompatible))
    return bool(diff.pending)


def _apply(conn: sqlite3.Connection, metadata: MetaData, diff: SchemaDiff) -> None:
    for table in metadata.sorted_tables:
        if table.name in diff.missing_tables:
            conn.execute(str(CreateTable(table).compile(dialect=_DIALECT)))
        for col in table.columns:
            if f"{table.name}.{col.name}" in diff.missing_columns:
                conn.execute(_add_column_sql(col))
        for index in table.indexes:
            if table.name in diff.missing_tables or index.name in diff.missing_indexes:
                conn.execute(str(CreateIndex(index).compile(dialect=_DIALECT)))
