import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from app.storage.migrations import (
    migrate_sqlite_consent_columns,
    migrate_sqlite_model_version,
    migrate_sqlite_multitenant,
)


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


def test_sqlite_multitenant_migration_preserves_data_and_updates_uniqueness():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE people (
            id INTEGER PRIMARY KEY,
            external_id VARCHAR(128) UNIQUE,
            name VARCHAR(200) NOT NULL,
            age_group VARCHAR(32) NOT NULL,
            class_name VARCHAR(128),
            active BOOLEAN NOT NULL,
            consent_granted_at DATETIME,
            consent_revoked_at DATETIME,
            consent_version VARCHAR(32),
            consent_document_ref VARCHAR(128),
            guardian_name VARCHAR(200),
            guardian_relation VARCHAR(64),
            guardian_verification_method VARCHAR(128),
            non_biometric_fallback BOOLEAN NOT NULL,
            created_at DATETIME NOT NULL
        )"""))
        conn.execute(text("""CREATE TABLE attendance (
            id INTEGER PRIMARY KEY,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            date DATE NOT NULL,
            recorded_at DATETIME NOT NULL,
            distance FLOAT,
            method VARCHAR(32) NOT NULL,
            device_id VARCHAR(128),
            UNIQUE(person_id, date)
        )"""))
        conn.execute(text("""CREATE TABLE events (
            id INTEGER PRIMARY KEY,
            result VARCHAR(24) NOT NULL,
            person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
            distance FLOAT,
            margin FLOAT,
            latency_ms INTEGER NOT NULL,
            created_at DATETIME NOT NULL,
            confirmed_at DATETIME
        )"""))
        conn.execute(text("""INSERT INTO people
            (id, external_id, name, age_group, active, non_biometric_fallback, created_at)
            VALUES (1, 'mat-1', 'Aluno A', 'adult', 1, 1, '2026-01-01')"""))
        conn.execute(text("""INSERT INTO attendance
            (id, person_id, date, recorded_at, method) VALUES (1, 1, '2026-01-02', '2026-01-02', 'face')"""))
        conn.execute(text("""INSERT INTO events
            (id, result, person_id, latency_ms, created_at) VALUES (1, 'recognized', 1, 10, '2026-01-02')"""))

    migrate_sqlite_multitenant(engine)
    migrate_sqlite_multitenant(engine)

    with engine.begin() as conn:
        people_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(people)")).all()}
        att_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(attendance)")).all()}
        event_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(events)")).all()}
        assert "school_id" in people_cols and "school_id" in att_cols and "school_id" in event_cols
        person = conn.execute(text("SELECT school_id, name, external_id FROM people WHERE id=1")).one()
        assert person.school_id == "default" and person.name == "Aluno A" and person.external_id == "mat-1"
        attendance = conn.execute(text("SELECT school_id, person_id FROM attendance WHERE id=1")).one()
        assert attendance.school_id == "default" and attendance.person_id == 1
        event = conn.execute(text("SELECT school_id FROM events WHERE id=1")).one()
        assert event.school_id == "default"
        credentials_table = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' AND name='api_credentials'")
        ).one()
        assert credentials_table.name == "api_credentials"

        # Composite uniqueness: same external_id can exist in another school...
        conn.execute(text("INSERT INTO people (id, school_id, external_id, name, age_group, created_at) VALUES (2, 'school-b', 'mat-1', 'Aluno B', 'adult', '2026-01-03')"))
        # ...but not twice in the same school.
        with pytest.raises(IntegrityError):
            with conn.begin_nested():
                conn.execute(text("INSERT INTO people (id, school_id, external_id, name, age_group, created_at) VALUES (3, 'school-b', 'mat-1', 'Aluno C', 'adult', '2026-01-03')"))

        # Attendance uniqueness is also per school.
        conn.execute(text("INSERT INTO attendance (id, school_id, person_id, date, recorded_at, method) VALUES (2, 'school-b', 2, '2026-01-02', '2026-01-02', 'face')"))
        with pytest.raises(IntegrityError):
            with conn.begin_nested():
                conn.execute(text("INSERT INTO attendance (id, school_id, person_id, date, recorded_at, method) VALUES (3, 'school-b', 2, '2026-01-02', '2026-01-02', 'face')"))
