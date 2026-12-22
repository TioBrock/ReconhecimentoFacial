from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import people as people_api
from app.api import recognition as recognition_api
from app.config import settings
from app.engine.deepface_engine import FaceAnalysis, face_engine
from app.main import app
from app.matching.matcher import invalidate_embedding_cache
from app.storage.crypto import encrypt_embedding
from app.storage.database import Base, get_db
from app.storage.models import Attendance, FaceTemplate, PendingFaceTemplate, Person, RecognitionEvent


@pytest.fixture()
def client_and_db(monkeypatch):
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def _fk(dbapi_connection, _record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(settings, "allow_non_adult_biometrics", False)
    monkeypatch.setattr(settings, "min_valid_frames", 3)
    monkeypatch.setattr(face_engine, "warmup", lambda: None)
    recognition_api._last_unknown_event.clear()
    invalidate_embedding_cache()

    with TestClient(app) as client:
        yield client, TestingSession

    app.dependency_overrides.clear()
    invalidate_embedding_cache()


AUTH = {"X-API-Key": "test-key"}


def _img(name: str = "f.jpg", content: bytes = b"fake-jpeg"):
    return ("files", (name, BytesIO(content), "image/jpeg"))


def test_minors_are_blocked_on_create_and_patch(client_and_db):
    client, _ = client_and_db
    assert client.post("/people", json={"name": "Menor", "age_group": "child"}, headers=AUTH).status_code == 403
    ok = client.post("/people", json={"name": "Adulto", "age_group": "adult"}, headers=AUTH)
    assert ok.status_code == 201
    pid = ok.json()["id"]
    assert client.patch(f"/people/{pid}", json={"age_group": "teen"}, headers=AUTH).status_code == 403
    assert client.patch(f"/people/{pid}", json={"name": "   "}, headers=AUTH).status_code == 422


def test_atomic_re_enrollment_preserves_existing_templates_on_cancel_and_mismatch(client_and_db, monkeypatch):
    client, Session = client_and_db
    pid = client.post("/people", json={"name": "Ana", "age_group": "adult"}, headers=AUTH).json()["id"]

    # Initial valid 5-photo enrollment
    monkeypatch.setattr(
        face_engine,
        "analyze",
        lambda *_args, **_kw: FaceAnalysis(embedding=[1.0, 0.0, 0.0], quality=0.9, anti_spoof_passed=True),
    )
    assert client.post(f"/people/{pid}/faces?begin=true", files=[_img("1.jpg")], headers=AUTH).status_code == 200
    for idx in (2, 3, 4):
        assert client.post(f"/people/{pid}/faces", files=[_img(f"{idx}.jpg")], headers=AUTH).status_code == 200
    assert client.post(f"/people/{pid}/faces?finalize=true", files=[_img("5.jpg")], headers=AUTH).status_code == 200

    # Start re-enrollment with a completely different embedding -> 2nd photo rejected
    seq = iter([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    monkeypatch.setattr(
        face_engine,
        "analyze",
        lambda *_args, **_kw: FaceAnalysis(embedding=next(seq), quality=0.9, anti_spoof_passed=True),
    )
    assert client.post(f"/people/{pid}/faces?begin=true", files=[_img("n1.jpg")], headers=AUTH).status_code == 200
    mismatch = client.post(f"/people/{pid}/faces", files=[_img("n2.jpg")], headers=AUTH)
    assert mismatch.status_code == 422
    assert "pessoas diferentes" in mismatch.json()["detail"]

    # Cancelling leaves original 5 templates and active=True intact
    assert client.post(f"/people/{pid}/faces/cancel", headers=AUTH).status_code == 204
    with Session() as db:
        person = db.get(Person, pid)
        assert person.active is True
        assert len(person.templates) == 5
        assert db.scalars(select(PendingFaceTemplate)).all() == []


def test_recognize_skips_one_bad_frame_but_fails_closed_on_spoof(client_and_db, monkeypatch):
    client, Session = client_and_db
    pid = client.post("/people", json={"name": "Bruno", "age_group": "adult", "class_name": "=CMD"}, headers=AUTH).json()["id"]
    monkeypatch.setattr(
        face_engine,
        "analyze",
        lambda *_args, **_kw: FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True),
    )
    assert client.post(f"/people/{pid}/faces?begin=true", files=[_img("1.jpg")], headers=AUTH).status_code == 200
    for idx in (2, 3, 4):
        assert client.post(f"/people/{pid}/faces", files=[_img(f"{idx}.jpg")], headers=AUTH).status_code == 200
    assert client.post(f"/people/{pid}/faces?finalize=true", files=[_img("5.jpg")], headers=AUTH).status_code == 200

    # 1 bad quality frame + 3 valid matching frames -> still recognized
    responses = iter([
        ValueError("Imagem borrada; mantenha o rosto imóvel"),
        FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True),
        FaceAnalysis(embedding=[0.99, 0.05], quality=0.9, anti_spoof_passed=True),
        FaceAnalysis(embedding=[0.98, 0.1], quality=0.9, anti_spoof_passed=True),
    ])

    def fake_analyze(*_args, **_kw):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(face_engine, "analyze", fake_analyze)
    res = client.post(
        "/recognize?device_id=kiosk-1",
        files=[_img("1.jpg"), _img("2.jpg"), _img("3.jpg"), _img("4.jpg")],
        headers=AUTH,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["result"] == "recognized"
    assert body["attendance_recorded"] is True
    assert body["frames_valid"] == 3
    assert body["frames_total"] == 4
    assert body["frames_agreed"] == 3

    # Second scan same day does not duplicate attendance
    responses2 = iter([FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True)] * 3)
    monkeypatch.setattr(face_engine, "analyze", lambda *_a, **_k: next(responses2))
    res2 = client.post("/recognize", files=[_img("1.jpg"), _img("2.jpg"), _img("3.jpg")], headers=AUTH)
    assert res2.status_code == 200
    assert res2.json()["attendance_recorded"] is False
    assert res2.json()["already_recorded_today"] is True

    # CSV export escapes formula injection
    csv_res = client.get("/attendance/export", headers=AUTH)
    assert csv_res.status_code == 200
    assert "'=CMD" in csv_res.text

    # Anti-spoof failure aborts immediately (fail-closed)
    spoof_seq = iter([
        FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True),
        ValueError("ANTI_SPOOF: A verificação anti-fraude rejeitou a captura"),
        FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True),
    ])

    def fake_spoof(*_a, **_k):
        item = next(spoof_seq)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(face_engine, "analyze", fake_spoof)
    spoof_res = client.post("/recognize", files=[_img("1.jpg"), _img("2.jpg"), _img("3.jpg")], headers=AUTH)
    assert spoof_res.status_code == 422
    assert spoof_res.json()["detail"]["reason_code"] == "anti_spoof_failed"

    # Delete cascades templates, pending templates, attendance, and unlinks events
    assert client.delete(f"/people/{pid}", headers=AUTH).status_code == 204
    with Session() as db:
        assert db.get(Person, pid) is None
        assert db.scalars(select(FaceTemplate)).all() == []
        assert db.scalars(select(Attendance)).all() == []
        events = db.scalars(select(RecognitionEvent)).all()
        assert events and all(ev.person_id is None for ev in events)


def test_hybrid_fusion_rejects_mixed_identities_in_same_burst(client_and_db, monkeypatch):
    client, _ = client_and_db
    monkeypatch.setattr(settings, "multi_frame_fusion", "hybrid")
    p1 = client.post("/people", json={"name": "Pessoa A", "age_group": "adult"}, headers=AUTH).json()["id"]
    p2 = client.post("/people", json={"name": "Pessoa B", "age_group": "adult"}, headers=AUTH).json()["id"]
    for pid, vec in ((p1, [1.0, 0.0]), (p2, [0.0, 1.0])):
        monkeypatch.setattr(
            face_engine,
            "analyze",
            lambda *_a, v=vec, **_k: FaceAnalysis(embedding=v, quality=0.9, anti_spoof_passed=True),
        )
        assert client.post(f"/people/{pid}/faces?begin=true", files=[_img("1.jpg")], headers=AUTH).status_code == 200
        for idx in (2, 3, 4):
            assert client.post(f"/people/{pid}/faces", files=[_img(f"{idx}.jpg")], headers=AUTH).status_code == 200
        assert client.post(f"/people/{pid}/faces?finalize=true", files=[_img("5.jpg")], headers=AUTH).status_code == 200

    # Mixed burst: 2 frames of A, 2 frames of B -> no majority Rank-1 agreement -> must be unknown
    mixed = iter([
        FaceAnalysis(embedding=[1.0, 0.0], quality=0.95, anti_spoof_passed=True),
        FaceAnalysis(embedding=[0.95, 0.1], quality=0.95, anti_spoof_passed=True),
        FaceAnalysis(embedding=[0.0, 1.0], quality=0.90, anti_spoof_passed=True),
        FaceAnalysis(embedding=[0.05, 0.99], quality=0.90, anti_spoof_passed=True),
    ])
    monkeypatch.setattr(face_engine, "analyze", lambda *_a, **_k: next(mixed))
    res = client.post("/recognize", files=[_img("1.jpg"), _img("2.jpg"), _img("3.jpg"), _img("4.jpg")], headers=AUTH)
    assert res.status_code == 200
    assert res.json()["result"] == "unknown"
    assert res.json()["fusion_mode"] == "hybrid"


def test_minor_requires_guardian_consent_and_revoke_wipes_biometrics(client_and_db, monkeypatch):
    client, Session = client_and_db
    monkeypatch.setattr(settings, "allow_non_adult_biometrics", True)
    monkeypatch.setattr(
        face_engine,
        "analyze",
        lambda *_a, **_k: FaceAnalysis(embedding=[1.0, 0.0], quality=0.9, anti_spoof_passed=True),
    )

    # Create student (< 12 years old)
    r = client.post("/people", json={"name": "Lucas Teste", "age_group": "child", "class_name": "5º A"}, headers=AUTH)
    assert r.status_code == 201
    sid = r.json()["id"]
    assert r.json()["consent_valid"] is False

    # Enrollment MUST be blocked without valid legal guardian consent
    no_consent = client.post(f"/people/{sid}/faces?begin=true", files=[_img("1.jpg")], headers=AUTH)
    assert no_consent.status_code == 403

    # titular_adulto relation rejected for minors
    bad_rel = client.post(
        f"/people/{sid}/consent",
        json={
            "guardian_name": "Lucas Teste",
            "guardian_relation": "titular_adulto",
            "guardian_verification_method": "assinatura_presencial",
            "consent_document_ref": "TERM-001",
        },
        headers=AUTH,
    )
    assert bad_rel.status_code == 422

    # Valid guardian consent unlocks 5-photo enrollment
    ok_consent = client.post(
        f"/people/{sid}/consent",
        json={
            "guardian_name": "Maria Responsável",
            "guardian_relation": "mae",
            "guardian_verification_method": "govbr",
            "consent_document_ref": "TERM-2026-0001",
            "consent_version": "v1.0",
        },
        headers=AUTH,
    )
    assert ok_consent.status_code == 200
    assert ok_consent.json()["consent_valid"] is True

    assert client.post(f"/people/{sid}/faces?begin=true", files=[_img("1.jpg")], headers=AUTH).status_code == 200
    for idx in (2, 3, 4):
        assert client.post(f"/people/{sid}/faces", files=[_img(f"{idx}.jpg")], headers=AUTH).status_code == 200
    assert client.post(f"/people/{sid}/faces?finalize=true", files=[_img("5.jpg")], headers=AUTH).status_code == 200

    # Revoking consent wipes templates immediately while keeping student for non-biometric fallback
    rev = client.post(f"/people/{sid}/consent/revoke", headers=AUTH)
    assert rev.status_code == 200
    body = rev.json()
    assert body["consent_valid"] is False
    assert body["active"] is False
    assert body["non_biometric_fallback"] is True
    assert body["face_templates"] == 0
    with Session() as db:
        assert db.get(Person, sid) is not None
        assert db.scalars(select(FaceTemplate).where(FaceTemplate.person_id == sid)).all() == []
        assert db.scalars(select(PendingFaceTemplate).where(PendingFaceTemplate.person_id == sid)).all() == []
