from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings


def normalize_database_url(database_url: str) -> str:
    """Normaliza URLs de PostgreSQL para usar o driver psycopg 3."""
    value = (database_url or "").strip()
    if not value:
        raise ValueError("DATABASE_URL não pode ficar vazio.")
    if value.startswith("postgres://"):
        return f"postgresql+psycopg://{value[len('postgres://'):]}"
    if value.startswith("postgresql://"):
        return f"postgresql+psycopg://{value[len('postgresql://'):]}"
    return value


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str | None = None, **engine_options: Any) -> Engine:
    """Cria o engine SQLAlchemy para SQLite local ou PostgreSQL em nuvem."""
    url = normalize_database_url(database_url or settings.database_url)
    is_sqlite = url.startswith("sqlite")
    is_postgres = url.startswith("postgresql")

    options: dict[str, Any] = dict(engine_options)
    connect_args: dict[str, Any] = dict(options.pop("connect_args", {}) or {})

    if is_sqlite:
        connect_args.setdefault("check_same_thread", False)
    else:
        options.setdefault("pool_pre_ping", settings.database_pool_pre_ping)
        options.setdefault("pool_recycle", settings.database_pool_recycle_seconds)

    if is_postgres:
        connect_args.setdefault("connect_timeout", settings.database_connect_timeout_seconds)

    engine = create_engine(url, connect_args=connect_args, **options)
    if is_sqlite:
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


engine = create_db_engine()

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
