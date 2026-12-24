import pytest
from sqlalchemy import inspect, text

from app.storage.database import create_db_engine, normalize_database_url
from app.storage.migrations import initialize_database


def test_normalize_database_url_supports_postgres_aliases_and_sqlite():
    assert (
        normalize_database_url("postgres://user:pass@host:5432/db?sslmode=require")
        == "postgresql+psycopg://user:pass@host:5432/db?sslmode=require"
    )
    assert (
        normalize_database_url("postgresql://user:pass@host:5432/db")
        == "postgresql+psycopg://user:pass@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@host:5432/db")
        == "postgresql+psycopg://user:pass@host:5432/db"
    )
    assert normalize_database_url("sqlite:///data/attendance.db") == "sqlite:///data/attendance.db"


def test_normalize_database_url_rejects_empty_value():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        normalize_database_url("   ")


def test_create_db_engine_configures_postgres_and_sqlite():
    postgres_engine = create_db_engine("postgresql://user:pass@localhost:5432/facial")
    assert postgres_engine.url.drivername == "postgresql+psycopg"
    assert postgres_engine.pool._pre_ping is True
    postgres_engine.dispose()

    sqlite_engine = create_db_engine("sqlite://")
    with sqlite_engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1
    sqlite_engine.dispose()


def test_initialize_database_creates_current_schema_idempotently():
    engine = create_db_engine("sqlite://")
    initialize_database(engine)
    initialize_database(engine)
    tables = set(inspect(engine).get_table_names())
    assert {
        "people",
        "face_templates",
        "pending_face_templates",
        "attendance",
        "events",
        "api_credentials",
    }.issubset(tables)
    engine.dispose()
