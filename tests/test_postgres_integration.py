import os
import uuid

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from app.storage.database import create_db_engine, normalize_database_url
from app.storage.migrations import initialize_database
from app.storage.models import ApiCredential, Attendance, FaceTemplate, Person, RecognitionEvent
from scripts.migrate_sqlite_to_postgres import copy_database

POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(
    not POSTGRES_URL,
    reason="Define TEST_POSTGRES_URL para rodar testes de integração PostgreSQL.",
)


@pytest.fixture()
def isolated_postgres_engine():
    base_url = normalize_database_url(POSTGRES_URL)
    admin = create_db_engine(base_url)
    schema = f"test_facial_{uuid.uuid4().hex[:12]}"
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    target = create_db_engine(
        base_url,
        connect_args={"options": f"-csearch_path={schema}"},
    )
    try:
        yield target
    finally:
        target.dispose()
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


def test_postgres_migration_upgrades_legacy_schema_idempotently(isolated_postgres_engine):
    engine = isolated_postgres_engine
    with engine.begin() as connection:
        connection.execute(
            text(
                """CREATE TABLE people (
                    id SERIAL PRIMARY KEY,
                    external_id VARCHAR(128) UNIQUE,
                    name VARCHAR(200) NOT NULL,
                    age_group VARCHAR(32) NOT NULL DEFAULT 'adult',
                    class_name VARCHAR(128),
                    active BOOLEAN NOT NULL DEFAULT TRUE,
                    consent_granted_at TIMESTAMPTZ,
                    consent_revoked_at TIMESTAMPTZ,
                    consent_version VARCHAR(32),
                    consent_document_ref VARCHAR(128),
                    guardian_name VARCHAR(200),
                    guardian_relation VARCHAR(64),
                    guardian_verification_method VARCHAR(128),
                    non_biometric_fallback BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )"""
            )
        )
        connection.execute(
            text(
                """CREATE TABLE face_templates (
                    id SERIAL PRIMARY KEY,
                    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    engine VARCHAR(64) NOT NULL,
                    model_version VARCHAR(32) NOT NULL,
                    embedding BYTEA NOT NULL,
                    quality FLOAT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )"""
            )
        )
        connection.execute(
            text(
                """CREATE TABLE attendance (
                    id SERIAL PRIMARY KEY,
                    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    date DATE NOT NULL,
                    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    distance FLOAT,
                    method VARCHAR(32) NOT NULL DEFAULT 'face',
                    device_id VARCHAR(128),
                    CONSTRAINT uq_attendance_person_date UNIQUE (person_id, date)
                )"""
            )
        )
        connection.execute(
            text(
                """CREATE TABLE events (
                    id SERIAL PRIMARY KEY,
                    result VARCHAR(24) NOT NULL,
                    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
                    distance FLOAT,
                    margin FLOAT,
                    latency_ms INTEGER NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    confirmed_at TIMESTAMPTZ
                )"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO people (external_id, name)
                VALUES ('mat-1', 'Ana')"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO face_templates
                (person_id, engine, model_version, embedding, quality)
                VALUES (1, 'opencv-sface-yunet', 'old', '\\x0102ff'::bytea, 0.9)"""
            )
        )
        connection.execute(
            text("INSERT INTO attendance (person_id, date) VALUES (1, '2026-12-01')")
        )
        connection.execute(
            text(
                "INSERT INTO events (result, person_id, latency_ms) VALUES ('recognized', 1, 10)"
            )
        )

    initialize_database(engine)
    initialize_database(engine)

    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {
        "people",
        "face_templates",
        "pending_face_templates",
        "attendance",
        "events",
        "api_credentials",
    }.issubset(tables)

    people_columns = {column["name"] for column in inspector.get_columns("people")}
    assert {"school_id", "consent_granted_at", "non_biometric_fallback"}.issubset(
        people_columns
    )
    assert ("school_id", "external_id") in {
        tuple(constraint.get("column_names") or ())
        for constraint in inspector.get_unique_constraints("people")
    }
    assert ("school_id", "person_id", "date") in {
        tuple(constraint.get("column_names") or ())
        for constraint in inspector.get_unique_constraints("attendance")
    }
    model_version = next(
        column
        for column in inspector.get_columns("face_templates")
        if column["name"] == "model_version"
    )
    assert model_version["type"].length == 64
    for table in ("people", "attendance", "events", "api_credentials"):
        assert any(
            index["name"] == f"ix_{table}_school_id" for index in inspector.get_indexes(table)
        )

    with Session(engine) as session:
        assert session.scalars(select(Person.school_id)).all() == ["default"]
        assert session.scalars(select(Attendance.school_id)).all() == ["default"]
        assert session.scalars(select(RecognitionEvent.school_id)).all() == ["default"]


def test_copy_database_to_postgres_preserves_data_and_sequences(
    tmp_path, isolated_postgres_engine
):
    source = create_db_engine(f"sqlite:///{tmp_path / 'source.db'}")
    initialize_database(source)
    with source.begin() as connection:
        connection.execute(
            text(
                """INSERT INTO people
                (id, school_id, external_id, name, age_group, active,
                 consent_version, consent_document_ref, non_biometric_fallback, created_at)
                VALUES (1, 'school-a', 'mat-1', 'Ana', 'adult', 1, 'v1', 'doc-1', 1, '2026-12-01 10:00:00')"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO face_templates
                (id, person_id, engine, model_version, embedding, quality, created_at)
                VALUES (1, 1, 'opencv-sface-yunet', 'SFace-YuNet-2026may', X'0102FF', 0.9, '2026-12-01 10:01:00')"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO attendance
                (id, school_id, person_id, date, recorded_at, method)
                VALUES (1, 'school-a', 1, '2026-12-01', '2026-12-01 10:02:00', 'face')"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO events
                (id, school_id, result, person_id, latency_ms, created_at)
                VALUES (1, 'school-a', 'recognized', 1, 12, '2026-12-01 10:02:01')"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO api_credentials
                (id, school_id, label, key_hash, scopes, active, created_at)
                VALUES (1, 'school-a', 'Quiosque', 'hash-1', 'read,recognize', 1, '2026-12-01 10:00:00')"""
            )
        )

    target = isolated_postgres_engine
    initialize_database(target)
    counts = copy_database(source, target)
    assert counts == {
        "people": 1,
        "face_templates": 1,
        "pending_face_templates": 0,
        "attendance": 1,
        "events": 1,
        "api_credentials": 1,
    }

    with Session(target) as session:
        person = session.get(Person, 1)
        assert person is not None
        assert person.school_id == "school-a"
        assert person.external_id == "mat-1"
        template = session.scalars(select(FaceTemplate)).one()
        assert bytes(template.embedding) == b"\x01\x02\xff"
        assert template.model_version == "SFace-YuNet-2026may"
        assert session.scalars(select(Attendance)).one().person_id == 1
        assert session.scalars(select(RecognitionEvent)).one().school_id == "school-a"
        assert session.scalars(select(ApiCredential)).one().key_hash == "hash-1"

    with target.begin() as connection:
        next_id = connection.execute(
            text(
                """INSERT INTO api_credentials
                (school_id, label, key_hash, scopes, active, created_at)
                VALUES ('school-a', 'Novo', 'hash-2', 'read', true, now())
                RETURNING id"""
            )
        ).scalar_one()
        assert next_id == 2
        connection.rollback()

    source.dispose()
