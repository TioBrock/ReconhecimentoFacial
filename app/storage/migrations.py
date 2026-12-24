from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


def _quote(engine: Engine, identifier: str) -> str:
    return engine.dialect.identifier_preparer.quote(identifier)


def migrate_sqlite_model_version(engine: Engine) -> None:
    """Idempotently widen face_templates.model_version for existing SQLite files."""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as connection:
        rows = connection.execute(text("PRAGMA table_info(face_templates)")).all()
        column = next((row for row in rows if row[1] == "model_version"), None)
        if column is None or "64" in str(column[2]):
            return
        connection.execute(text("ALTER TABLE face_templates RENAME TO face_templates_old_version"))
        connection.execute(text("""CREATE TABLE face_templates (
            id INTEGER NOT NULL PRIMARY KEY,
            person_id INTEGER NOT NULL,
            engine VARCHAR(64) NOT NULL,
            model_version VARCHAR(64) NOT NULL,
            embedding BLOB NOT NULL,
            quality FLOAT NOT NULL,
            created_at DATETIME NOT NULL,
            FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE
        )"""))
        connection.execute(text("""INSERT INTO face_templates
            (id, person_id, engine, model_version, embedding, quality, created_at)
            SELECT id, person_id, engine, model_version, embedding, quality, created_at
            FROM face_templates_old_version"""))
        connection.execute(text("DROP TABLE face_templates_old_version"))


_PEOPLE_CONSENT_COLUMNS = (
    ("consent_granted_at", "DATETIME"),
    ("consent_revoked_at", "DATETIME"),
    ("consent_version", "VARCHAR(32)"),
    ("consent_document_ref", "VARCHAR(128)"),
    ("guardian_name", "VARCHAR(200)"),
    ("guardian_relation", "VARCHAR(64)"),
    ("guardian_verification_method", "VARCHAR(128)"),
    ("non_biometric_fallback", "BOOLEAN NOT NULL DEFAULT 1"),
)


def migrate_sqlite_consent_columns(engine: Engine) -> None:
    """Idempotently add LGPD consent metadata columns to existing SQLite people table."""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as connection:
        rows = connection.execute(text("PRAGMA table_info(people)")).all()
        if not rows:
            return
        existing = {row[1] for row in rows}
        for col_name, col_type in _PEOPLE_CONSENT_COLUMNS:
            if col_name not in existing:
                connection.execute(text(f"ALTER TABLE people ADD COLUMN {col_name} {col_type}"))


def _table_columns(cursor, table: str) -> set[str]:
    return {row[1] for row in cursor.execute(f"PRAGMA table_info({table})").fetchall()}


def _unique_column_sets(cursor, table: str) -> list[tuple[str, ...]]:
    result: list[tuple[str, ...]] = []
    for index_row in cursor.execute(f"PRAGMA index_list({table})").fetchall():
        if not index_row[2]:
            continue
        columns = tuple(
            row[2] for row in cursor.execute(f"PRAGMA index_info({index_row[1]})").fetchall()
        )
        result.append(columns)
    return result


def _copy_expression(columns: set[str], name: str, default_sql: str = "NULL") -> str:
    if name == "school_id":
        return "COALESCE(school_id, 'default')" if "school_id" in columns else "'default'"
    return name if name in columns else default_sql


def migrate_sqlite_multitenant(engine: Engine) -> None:
    """Idempotently add school_id isolation and composite uniqueness to existing SQLite files."""
    if engine.dialect.name != "sqlite":
        return
    raw = engine.raw_connection()
    cursor = raw.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=OFF")
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS api_credentials (
            id INTEGER NOT NULL PRIMARY KEY,
            school_id VARCHAR(64) NOT NULL,
            label VARCHAR(128) NOT NULL,
            key_hash VARCHAR(64) NOT NULL UNIQUE,
            scopes VARCHAR(255) NOT NULL,
            active BOOLEAN NOT NULL DEFAULT 1,
            created_at DATETIME NOT NULL,
            last_used_at DATETIME
        )"""
        )

        people_cols = _table_columns(cursor, "people")
        if people_cols:
            people_uniques = _unique_column_sets(cursor, "people")
            needs_people_rebuild = (
                "school_id" not in people_cols
                or ("external_id",) in people_uniques
            )
            if needs_people_rebuild:
                cursor.execute("""CREATE TABLE people_multi_new (
                    id INTEGER NOT NULL PRIMARY KEY,
                    school_id VARCHAR(64) NOT NULL DEFAULT 'default',
                    external_id VARCHAR(128),
                    name VARCHAR(200) NOT NULL,
                    age_group VARCHAR(32) NOT NULL DEFAULT 'adult',
                    class_name VARCHAR(128),
                    active BOOLEAN NOT NULL DEFAULT 1,
                    consent_granted_at DATETIME,
                    consent_revoked_at DATETIME,
                    consent_version VARCHAR(128),
                    consent_document_ref VARCHAR(128),
                    guardian_name VARCHAR(200),
                    guardian_relation VARCHAR(64),
                    guardian_verification_method VARCHAR(128),
                    non_biometric_fallback BOOLEAN NOT NULL DEFAULT 1,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT uq_people_school_external_id UNIQUE (school_id, external_id)
                )""")
                target_columns = [
                    ("id", "id"),
                    ("school_id", _copy_expression(people_cols, "school_id")),
                    ("external_id", "external_id" if "external_id" in people_cols else "NULL"),
                    ("name", "name" if "name" in people_cols else "''"),
                    ("age_group", "age_group" if "age_group" in people_cols else "'adult'"),
                    ("class_name", "class_name" if "class_name" in people_cols else "NULL"),
                    ("active", "active" if "active" in people_cols else "1"),
                    ("consent_granted_at", "consent_granted_at" if "consent_granted_at" in people_cols else "NULL"),
                    ("consent_revoked_at", "consent_revoked_at" if "consent_revoked_at" in people_cols else "NULL"),
                    ("consent_version", "consent_version" if "consent_version" in people_cols else "NULL"),
                    ("consent_document_ref", "consent_document_ref" if "consent_document_ref" in people_cols else "NULL"),
                    ("guardian_name", "guardian_name" if "guardian_name" in people_cols else "NULL"),
                    ("guardian_relation", "guardian_relation" if "guardian_relation" in people_cols else "NULL"),
                    ("guardian_verification_method", "guardian_verification_method" if "guardian_verification_method" in people_cols else "NULL"),
                    ("non_biometric_fallback", "non_biometric_fallback" if "non_biometric_fallback" in people_cols else "1"),
                    ("created_at", "created_at" if "created_at" in people_cols else "CURRENT_TIMESTAMP"),
                ]
                cursor.execute(
                    f"INSERT INTO people_multi_new ({', '.join(c for c, _ in target_columns)}) "
                    f"SELECT {', '.join(e for _, e in target_columns)} FROM people"
                )
                cursor.execute("DROP TABLE people")
                cursor.execute("ALTER TABLE people_multi_new RENAME TO people")

        attendance_cols = _table_columns(cursor, "attendance")
        if attendance_cols:
            attendance_uniques = _unique_column_sets(cursor, "attendance")
            needs_attendance_rebuild = (
                "school_id" not in attendance_cols
                or ("person_id", "date") in attendance_uniques
                or ("school_id", "person_id", "date") not in attendance_uniques
            )
            if needs_attendance_rebuild:
                cursor.execute("""CREATE TABLE attendance_multi_new (
                    id INTEGER NOT NULL PRIMARY KEY,
                    school_id VARCHAR(64) NOT NULL DEFAULT 'default',
                    person_id INTEGER NOT NULL,
                    date DATE NOT NULL,
                    recorded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    distance FLOAT,
                    method VARCHAR(32) NOT NULL DEFAULT 'face',
                    device_id VARCHAR(128),
                    FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE,
                    CONSTRAINT uq_attendance_school_person_date UNIQUE (school_id, person_id, date)
                )""")
                target_columns = [
                    ("id", "id"),
                    ("school_id", _copy_expression(attendance_cols, "school_id")),
                    ("person_id", "person_id"),
                    ("date", "date"),
                    ("recorded_at", "recorded_at" if "recorded_at" in attendance_cols else "CURRENT_TIMESTAMP"),
                    ("distance", "distance" if "distance" in attendance_cols else "NULL"),
                    ("method", "method" if "method" in attendance_cols else "'face'"),
                    ("device_id", "device_id" if "device_id" in attendance_cols else "NULL"),
                ]
                cursor.execute(
                    f"INSERT INTO attendance_multi_new ({', '.join(c for c, _ in target_columns)}) "
                    f"SELECT {', '.join(e for _, e in target_columns)} FROM attendance"
                )
                cursor.execute("DROP TABLE attendance")
                cursor.execute("ALTER TABLE attendance_multi_new RENAME TO attendance")

        events_cols = _table_columns(cursor, "events")
        if events_cols and "school_id" not in events_cols:
            cursor.execute(
                "ALTER TABLE events ADD COLUMN school_id VARCHAR(64) NOT NULL DEFAULT 'default'"
            )

        cursor.execute("CREATE INDEX IF NOT EXISTS ix_people_school_id ON people (school_id)")
        if _table_columns(cursor, "attendance"):
            cursor.execute("CREATE INDEX IF NOT EXISTS ix_attendance_school_id ON attendance (school_id)")
        if _table_columns(cursor, "events"):
            cursor.execute("CREATE INDEX IF NOT EXISTS ix_events_school_id ON events (school_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS ix_api_credentials_school_id ON api_credentials (school_id)")
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()
            raw.close()


_POSTGRES_PEOPLE_COLUMNS = (
    ("school_id", "VARCHAR(64) NOT NULL DEFAULT 'default'"),
    ("external_id", "VARCHAR(128)"),
    ("consent_granted_at", "TIMESTAMP WITH TIME ZONE"),
    ("consent_revoked_at", "TIMESTAMP WITH TIME ZONE"),
    ("consent_version", "VARCHAR(32)"),
    ("consent_document_ref", "VARCHAR(128)"),
    ("guardian_name", "VARCHAR(200)"),
    ("guardian_relation", "VARCHAR(64)"),
    ("guardian_verification_method", "VARCHAR(128)"),
    ("non_biometric_fallback", "BOOLEAN NOT NULL DEFAULT TRUE"),
)


def _postgres_add_column(
    connection,
    engine: Engine,
    table: str,
    column: str,
    definition: str,
) -> None:
    connection.execute(
        text(
            f"ALTER TABLE {_quote(engine, table)} "
            f"ADD COLUMN IF NOT EXISTS {_quote(engine, column)} {definition}"
        )
    )


def _postgres_drop_legacy_unique_constraints(
    connection,
    engine: Engine,
    table: str,
    legacy_column_sets: set[tuple[str, ...]],
) -> None:
    inspector = inspect(connection)
    quoted_table = _quote(engine, table)
    for constraint in inspector.get_unique_constraints(table):
        columns = tuple(constraint.get("column_names") or ())
        name = constraint.get("name")
        if name and columns in legacy_column_sets:
            connection.execute(
                text(
                    f"ALTER TABLE {quoted_table} "
                    f"DROP CONSTRAINT IF EXISTS {_quote(engine, name)}"
                )
            )

    inspector = inspect(connection)
    for index in inspector.get_indexes(table):
        name = index.get("name")
        columns = tuple(index.get("column_names") or ())
        if name and index.get("unique") and columns in legacy_column_sets:
            connection.execute(text(f"DROP INDEX IF EXISTS {_quote(engine, name)}"))


def _postgres_ensure_unique_constraint(
    connection,
    engine: Engine,
    table: str,
    constraint_name: str,
    columns: tuple[str, ...],
) -> None:
    inspector = inspect(connection)
    existing_constraints = {
        tuple(constraint.get("column_names") or ())
        for constraint in inspector.get_unique_constraints(table)
    }
    if columns in existing_constraints:
        return
    existing_unique_indexes = {
        tuple(index.get("column_names") or ())
        for index in inspector.get_indexes(table)
        if index.get("unique")
    }
    if columns in existing_unique_indexes:
        return
    quoted_columns = ", ".join(_quote(engine, column) for column in columns)
    connection.execute(
        text(
            f"ALTER TABLE {_quote(engine, table)} "
            f"ADD CONSTRAINT {_quote(engine, constraint_name)} UNIQUE ({quoted_columns})"
        )
    )


def migrate_postgres_multitenant(engine: Engine) -> None:
    """Idempotently upgrades PostgreSQL schemas to multi-tenant isolation."""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as connection:
        tables = set(inspect(connection).get_table_names())

        if "people" in tables:
            for column, definition in _POSTGRES_PEOPLE_COLUMNS:
                _postgres_add_column(connection, engine, "people", column, definition)
            connection.execute(
                text(
                    "UPDATE people SET school_id = 'default' "
                    "WHERE school_id IS NULL OR school_id = ''"
                )
            )
            _postgres_drop_legacy_unique_constraints(
                connection,
                engine,
                "people",
                {("external_id",)},
            )
            _postgres_ensure_unique_constraint(
                connection,
                engine,
                "people",
                "uq_people_school_external_id",
                ("school_id", "external_id"),
            )

        if "face_templates" in tables:
            columns = {
                column["name"]: column
                for column in inspect(connection).get_columns("face_templates")
            }
            model_version = columns.get("model_version")
            if model_version is not None:
                length = getattr(model_version["type"], "length", None)
                if length is not None and length < 64:
                    connection.execute(
                        text(
                            "ALTER TABLE face_templates "
                            "ALTER COLUMN model_version TYPE VARCHAR(64)"
                        )
                    )

        if "attendance" in tables:
            _postgres_add_column(
                connection,
                engine,
                "attendance",
                "school_id",
                "VARCHAR(64) NOT NULL DEFAULT 'default'",
            )
            connection.execute(
                text(
                    "UPDATE attendance SET school_id = 'default' "
                    "WHERE school_id IS NULL OR school_id = ''"
                )
            )
            _postgres_drop_legacy_unique_constraints(
                connection,
                engine,
                "attendance",
                {("person_id", "date")},
            )
            _postgres_ensure_unique_constraint(
                connection,
                engine,
                "attendance",
                "uq_attendance_school_person_date",
                ("school_id", "person_id", "date"),
            )

        if "events" in tables:
            _postgres_add_column(
                connection,
                engine,
                "events",
                "school_id",
                "VARCHAR(64) NOT NULL DEFAULT 'default'",
            )
            connection.execute(
                text(
                    "UPDATE events SET school_id = 'default' "
                    "WHERE school_id IS NULL OR school_id = ''"
                )
            )

        tables = set(inspect(connection).get_table_names())
        for table, index_name in (
            ("people", "ix_people_school_id"),
            ("attendance", "ix_attendance_school_id"),
            ("events", "ix_events_school_id"),
            ("api_credentials", "ix_api_credentials_school_id"),
        ):
            if table in tables:
                connection.execute(
                    text(
                        f"CREATE INDEX IF NOT EXISTS {_quote(engine, index_name)} "
                        f"ON {_quote(engine, table)} ({_quote(engine, 'school_id')})"
                    )
                )


def initialize_database(engine: Engine) -> None:
    """Creates missing tables and runs idempotent migrations for the active dialect."""
    from app.storage import models  # noqa: F401 - registers SQLAlchemy models
    from app.storage.database import Base

    Base.metadata.create_all(bind=engine)
    if engine.dialect.name == "sqlite":
        migrate_sqlite_model_version(engine)
        migrate_sqlite_consent_columns(engine)
        migrate_sqlite_multitenant(engine)
    elif engine.dialect.name == "postgresql":
        migrate_postgres_multitenant(engine)
