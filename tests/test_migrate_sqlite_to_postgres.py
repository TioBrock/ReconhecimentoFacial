import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.storage.database import create_db_engine
from app.storage.migrations import initialize_database
from app.storage.models import (
    ApiCredential,
    Attendance,
    FaceTemplate,
    Person,
    RecognitionEvent,
)
from scripts import migrate_sqlite_to_postgres as migration_script


def _create_source_database(path):
    engine = create_db_engine(f"sqlite:///{path}")
    initialize_database(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                """INSERT INTO people
                (id, school_id, external_id, name, age_group, active,
                 consent_version, consent_document_ref, non_biometric_fallback, created_at)
                VALUES
                (1, 'school-a', 'mat-1', 'Ana', 'adult', 1, 'v1', 'doc-1', 1, '2026-12-01 10:00:00'),
                (2, 'school-a', 'mat-2', 'Bruno', 'adult', 1, NULL, NULL, 1, '2026-12-01 10:05:00')"""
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
    return engine


def test_copy_database_preserves_ids_binary_and_temporal_data(tmp_path):
    source = _create_source_database(tmp_path / "source.db")
    target = create_db_engine("sqlite://")
    initialize_database(target)

    counts = migration_script.copy_database(source, target)

    assert counts == {
        "people": 2,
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
        assert person.created_at.isoformat().startswith("2026-12-01T10:00:00")
        template = session.scalars(select(FaceTemplate)).one()
        assert template.id == 1
        assert bytes(template.embedding) == b"\x01\x02\xff"
        attendance = session.scalars(select(Attendance)).one()
        assert attendance.person_id == 1
        event = session.scalars(select(RecognitionEvent)).one()
        assert event.school_id == "school-a"
        credential = session.scalars(select(ApiCredential)).one()
        assert credential.key_hash == "hash-1"
    source.dispose()
    target.dispose()


def test_copy_database_requires_replace_when_target_has_rows(tmp_path):
    source = _create_source_database(tmp_path / "source.db")
    target = create_db_engine("sqlite://")
    initialize_database(target)
    migration_script.copy_database(source, target)

    with pytest.raises(RuntimeError, match="já contém dados"):
        migration_script.copy_database(source, target)

    with source.begin() as connection:
        connection.execute(
            text(
                """INSERT INTO people
                (id, school_id, external_id, name, age_group, active,
                 non_biometric_fallback, created_at)
                VALUES (3, 'school-a', 'mat-3', 'Carla', 'adult', 1, 1, '2026-12-01 10:10:00')"""
            )
        )
    counts = migration_script.copy_database(source, target, replace=True)
    assert counts["people"] == 3
    with Session(target) as session:
        assert session.scalars(select(Person.id).order_by(Person.id)).all() == [1, 2, 3]
    source.dispose()
    target.dispose()


def test_copy_database_fills_defaults_for_legacy_source_schema(tmp_path):
    source = create_db_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with source.begin() as connection:
        connection.execute(
            text(
                """CREATE TABLE people (
                    id INTEGER PRIMARY KEY,
                    external_id VARCHAR(128),
                    name VARCHAR(200) NOT NULL,
                    age_group VARCHAR(32) NOT NULL,
                    class_name VARCHAR(128),
                    active BOOLEAN NOT NULL,
                    created_at DATETIME NOT NULL
                )"""
            )
        )
        connection.execute(
            text(
                """INSERT INTO people
                (id, external_id, name, age_group, active, created_at)
                VALUES (1, 'mat-1', 'Ana', 'adult', 1, '2026-12-01 10:00:00')"""
            )
        )
    target = create_db_engine("sqlite://")
    initialize_database(target)

    counts = migration_script.copy_database(source, target)

    assert counts["people"] == 1
    with Session(target) as session:
        person = session.scalars(select(Person)).one()
        assert person.school_id == "default"
        assert person.non_biometric_fallback is True
    source.dispose()
    target.dispose()


def test_migration_cli_rejects_non_postgres_target(tmp_path):
    source_path = tmp_path / "source.db"
    source = create_db_engine(f"sqlite:///{source_path}")
    initialize_database(source)
    source.dispose()

    with pytest.raises(SystemExit) as exc_info:
        migration_script.main(
            [
                "--sqlite-path",
                str(source_path),
                "--database-url",
                f"sqlite:///{source_path}",
            ]
        )
    assert exc_info.value.code == 2
