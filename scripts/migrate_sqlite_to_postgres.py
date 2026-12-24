#!/usr/bin/env python3
"""Copia os dados do SQLite local para um PostgreSQL existente."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import MetaData, Table, func, inspect, select, text
from sqlalchemy.engine import Engine, make_url

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.storage import models  # noqa: F401 - registra os modelos no metadata
from app.storage.database import Base, create_db_engine, normalize_database_url
from app.storage.migrations import initialize_database

TABLE_ORDER = (
    "people",
    "face_templates",
    "pending_face_templates",
    "attendance",
    "events",
    "api_credentials",
)

COLUMN_DEFAULTS: dict[str, Any] = {
    "school_id": "default",
    "age_group": "adult",
    "active": True,
    "non_biometric_fallback": True,
    "method": "face",
    "label": "",
    "scopes": "read,enroll,recognize",
    "quality": 0.0,
    "latency_ms": 0,
}


def _load_source_tables(source_engine: Engine) -> dict[str, Table]:
    tables: dict[str, Table] = {}
    with source_engine.connect() as connection:
        existing = set(inspect(connection).get_table_names())
        for table_name in TABLE_ORDER:
            if table_name in existing:
                tables[table_name] = Table(
                    table_name,
                    MetaData(),
                    autoload_with=connection,
                )
    return tables


def _read_source_rows(
    source_engine: Engine,
    source_table: Table,
    target_table: Table,
) -> list[dict[str, Any]]:
    source_columns = {column.name for column in source_table.columns}
    target_columns = [column.name for column in target_table.columns]
    selected_columns = [name for name in target_columns if name in source_columns]
    missing_defaults = {
        name: COLUMN_DEFAULTS[name]
        for name in target_columns
        if name not in source_columns and name in COLUMN_DEFAULTS
    }

    statement = select(*(source_table.c[name] for name in selected_columns))
    if "id" in source_columns:
        statement = statement.order_by(source_table.c.id)

    rows: list[dict[str, Any]] = []
    with source_engine.connect() as connection:
        for mapping in connection.execute(statement).mappings():
            row = {name: mapping[name] for name in selected_columns}
            row.update(missing_defaults)
            rows.append(row)
    return rows


def _reset_postgres_sequences(connection, table_name: str, target_table: Table) -> None:
    sequence_name = connection.execute(
        text("SELECT pg_get_serial_sequence(:table_name, 'id')"),
        {"table_name": table_name},
    ).scalar()
    if not sequence_name:
        return
    max_id, count = connection.execute(
        select(func.max(target_table.c.id), func.count()).select_from(target_table)
    ).one()
    value = int(max_id) if max_id is not None else 1
    connection.execute(
        text("SELECT setval(CAST(:sequence_name AS regclass), :value, :is_called)"),
        {
            "sequence_name": sequence_name,
            "value": value,
            "is_called": count > 0,
        },
    )


def copy_database(
    source_engine: Engine,
    target_engine: Engine,
    *,
    replace: bool = False,
    chunk_size: int = 500,
) -> dict[str, int]:
    """Copia tabelas do SQLite de origem para o engine de destino."""
    if chunk_size < 1:
        raise ValueError("chunk_size deve ser maior que zero.")

    source_tables = _load_source_tables(source_engine)
    if not source_tables:
        raise RuntimeError("Nenhuma tabela reconhecida foi encontrada no banco SQLite de origem.")

    table_names = [name for name in TABLE_ORDER if name in source_tables]
    target_tables = {
        name: Base.metadata.tables[name]
        for name in table_names
        if name in Base.metadata.tables
    }
    all_target_tables = {
        name: Base.metadata.tables[name]
        for name in TABLE_ORDER
        if name in Base.metadata.tables
    }

    copied_counts: dict[str, int] = {}
    with target_engine.begin() as connection:
        non_empty = []
        for name in TABLE_ORDER:
            target_table = all_target_tables.get(name)
            if target_table is None:
                continue
            count = connection.scalar(select(func.count()).select_from(target_table))
            if count:
                non_empty.append(f"{name}={count}")
        if non_empty and not replace:
            raise RuntimeError(
                "O banco de destino já contém dados ("
                + ", ".join(non_empty)
                + "). Use --replace para limpar as tabelas antes de migrar."
            )

        if replace:
            for name in reversed(TABLE_ORDER):
                target_table = all_target_tables.get(name)
                if target_table is not None:
                    connection.execute(target_table.delete())

        for name in table_names:
            target_table = target_tables.get(name)
            if target_table is None:
                continue
            rows = _read_source_rows(source_engine, source_tables[name], target_table)
            for offset in range(0, len(rows), chunk_size):
                batch = rows[offset:offset + chunk_size]
                if batch:
                    connection.execute(target_table.insert(), batch)
            copied_counts[name] = len(rows)

        for name, target_table in target_tables.items():
            actual = connection.scalar(select(func.count()).select_from(target_table))
            expected = copied_counts.get(name, 0)
            if actual != expected:
                raise RuntimeError(
                    f"Contagem divergente em {name}: esperado {expected}, encontrado {actual}."
                )

        if target_engine.dialect.name == "postgresql":
            for name in table_names:
                target_table = target_tables.get(name)
                if target_table is not None:
                    _reset_postgres_sequences(connection, name, target_table)

    return copied_counts


def _safe_url(database_url: str) -> str:
    try:
        return make_url(database_url).render_as_string(hide_password=True)
    except Exception:
        return "<DATABASE_URL inválida>"


def _sanitize_error(message: str, raw_url: str) -> str:
    sanitized = message.replace(raw_url, _safe_url(raw_url))
    try:
        parsed = make_url(raw_url)
        if parsed.password:
            sanitized = sanitized.replace(parsed.password, "***")
    except Exception:
        pass
    return sanitized


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Migra os dados do SQLite local para PostgreSQL preservando IDs, "
            "presenças, credenciais e embeddings cifrados."
        )
    )
    parser.add_argument(
        "--sqlite-path",
        default="data/attendance.db",
        help="Caminho do arquivo SQLite de origem (padrão: data/attendance.db).",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help=(
            "DATABASE_URL do PostgreSQL de destino. Se omitido, usa "
            "TARGET_DATABASE_URL, DATABASE_URL ou o .env."
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Limpa as tabelas do destino antes de copiar (destrutivo).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    sqlite_path = Path(args.sqlite_path).expanduser().resolve()
    if not sqlite_path.is_file():
        parser.error(f"Arquivo SQLite não encontrado: {sqlite_path}")

    raw_target = (
        args.database_url
        or os.environ.get("TARGET_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or settings.database_url
    )
    try:
        target_url = normalize_database_url(raw_target)
    except ValueError as exc:
        parser.error(str(exc))

    if not target_url.startswith("postgresql+psycopg://"):
        parser.error(
            "A URL de destino deve ser PostgreSQL, por exemplo: "
            "postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require"
        )

    source_engine = create_db_engine(f"sqlite:///{sqlite_path}")
    target_engine = create_db_engine(target_url)

    try:
        with target_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        initialize_database(target_engine)
        counts = copy_database(source_engine, target_engine, replace=args.replace)
    except Exception as exc:
        message = _sanitize_error(str(exc), raw_target)
        print(f"Falha na migração: {type(exc).__name__}: {message}", file=sys.stderr)
        return 1
    finally:
        source_engine.dispose()
        target_engine.dispose()

    print(f"Migração concluída para {_safe_url(target_url)}")
    for table_name, count in counts.items():
        print(f"  {table_name}: {count}")
    print(
        "Mantenha a mesma EMBEDDING_ENCRYPTION_KEY no serviço de destino e "
        "faça backup protegido antes de trocar o DATABASE_URL."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
