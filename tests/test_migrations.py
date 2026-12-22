from sqlalchemy import create_engine, text

from app.storage.migrations import migrate_sqlite_consent_columns, migrate_sqlite_model_version


def test_sqlite_model_version_migration_is_idempotent_and_preserves_data():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE people (id INTEGER PRIMARY KEY)"))
        conn.execute(text("CREATE TABLE face_templates (id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL, engine VARCHAR(64) NOT NULL, model_version VARCHAR(32) NOT NULL, embedding BLOB NOT NULL, quality FLOAT NOT NULL, created_at DATETIME NOT NULL, FOREIGN KEY(person_id) REFERENCES people(id))"))
        conn.execute(text("INSERT INTO people(id) VALUES(1)"))
        conn.execute(text("INSERT INTO face_templates VALUES(1,1,'test','old-version',X'01',0.9,'2026-01-01')"))
    migrate_sqlite_model_version(engine)
    migrate_sqlite_model_version(engine)
    with engine.connect() as conn:
        columns = conn.execute(text("PRAGMA table_info(face_templates)")).all()
        version = next(row for row in columns if row[1] == "model_version")
        record = conn.execute(text("SELECT model_version, embedding FROM face_templates WHERE id=1")).one()
        assert "64" in version[2]
        assert record.model_version == "old-version"
        assert record.embedding == b"\x01"


def test_sqlite_consent_columns_migration_is_idempotent():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE people (id INTEGER PRIMARY KEY, name VARCHAR(200) NOT NULL)"))
        conn.execute(text("INSERT INTO people(id, name) VALUES(1, 'Estudante A')"))
    migrate_sqlite_consent_columns(engine)
    migrate_sqlite_consent_columns(engine)
    with engine.connect() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(people)")).all()}
        assert "consent_granted_at" in cols
        assert "consent_revoked_at" in cols
        assert "consent_document_ref" in cols
        assert "guardian_name" in cols
        assert "non_biometric_fallback" in cols
        row = conn.execute(text("SELECT name, non_biometric_fallback FROM people WHERE id=1")).one()
        assert row.name == "Estudante A"
        assert row.non_biometric_fallback == 1
