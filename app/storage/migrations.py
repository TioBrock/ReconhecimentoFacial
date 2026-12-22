from sqlalchemy import text
from sqlalchemy.engine import Engine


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
