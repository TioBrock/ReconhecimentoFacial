from datetime import date
import csv
import io
from time import monotonic, perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
import numpy as np
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.auth import Auth
from app.config import settings
from app.engine.deepface_engine import face_engine
from app.matching.matcher import classify, consensus, rank_people
from app.storage.database import get_db
from app.storage.models import Attendance, FaceTemplate, Person, RecognitionEvent

router = APIRouter(tags=["recognition", "attendance"])
_last_unknown_event: dict[str, float] = {}
UNKNOWN_EVENT_INTERVAL_SECONDS = 30
Db = Annotated[Session, Depends(get_db)]


@router.post("/recognize")
async def recognize(
    db: Db,
    auth: Auth,
    files: Annotated[list[UploadFile], File()],
    device_id: Annotated[str | None, Query(max_length=128)] = None,
) -> dict:
    auth.require_scope("recognize")
    if not 3 <= len(files) <= settings.max_images:
        raise HTTPException(status_code=422, detail=f"Envie de 3 a {settings.max_images} quadros")
    active_people = db.scalars(
        select(Person).where(
            Person.active.is_(True),
            Person.school_id == auth.school_id,
        )
    ).all()
    people = [
        person for person in active_people
        if any(
            template.engine == face_engine.name
            and template.model_version == face_engine.model_version
            for template in person.templates
        )
    ]
    if not people:
        detail = (
            f"Atualize os cadastros para o motor {face_engine.model_version} antes de reconhecer."
            if active_people else "Ainda não há rostos cadastrados. Cadastre um voluntário adulto."
        )
        raise HTTPException(status_code=409, detail=detail)
    start = perf_counter()
    valid_analyses = []
    frame_ranks = []
    frame_results = []
    rejection_reasons: dict[str, int] = {}
    for upload in files:
        try:
            if upload.content_type not in {"image/jpeg", "image/png"}:
                raise ValueError("Use somente JPEG ou PNG")
            content = await upload.read(settings.max_image_bytes + 1)
            if len(content) > settings.max_image_bytes:
                raise ValueError("Cada quadro deve ter no máximo 8 MB")
            analysis = await run_in_threadpool(face_engine.analyze, content, settings.allow_background_faces)
            ranked = rank_people(analysis.embedding, people)
            valid_analyses.append(analysis)
            frame_ranks.append(ranked)
            frame_results.append(classify(ranked))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            if str(exc).startswith("ANTI_SPOOF:"):
                raise HTTPException(status_code=422, detail={"reason_code": "anti_spoof_failed", "message": str(exc).split(":", 1)[1].strip()}) from exc
            reason = str(exc).split(";", 1)[0]
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    if len(frame_results) < settings.min_valid_frames:
        raise HTTPException(status_code=422, detail={"reason_code": "insufficient_valid_frames", "message": "Quadros válidos insuficientes; ajuste o rosto e tente novamente.", "frames_valid": len(frame_results), "frames_total": len(files), "rejection_reasons": rejection_reasons})

    fusion_mode = settings.multi_frame_fusion.lower()
    if fusion_mode in {"weighted_embedding", "hybrid"}:
        weights = np.asarray([max(0.1, float(a.quality)) for a in valid_analyses], dtype=np.float32)
        matrix = np.asarray([a.embedding for a in valid_analyses], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        fused = (matrix * weights[:, None]).sum(axis=0)
        fused_norm = float(np.linalg.norm(fused))
        if fused_norm <= 1e-12 or not np.isfinite(fused_norm):
            decision = {"status": "unknown", "person": None, "distance": None, "margin": None, "frames_agreed": 0}
        else:
            fused_list = (fused / fused_norm).tolist()
            fused_decision = classify(rank_people(fused_list, people))
            fused_person = fused_decision["person"]
            required = len(frame_results) // 2 + 1
            rank1_agreed = sum(
                1 for ranked in frame_ranks
                if fused_person is not None and ranked and ranked[0][0].id == fused_person.id
            )
            if fusion_mode == "hybrid":
                if fused_decision["status"] == "recognized" and fused_person is not None and rank1_agreed >= required:
                    decision = {**fused_decision, "frames_agreed": rank1_agreed}
                else:
                    decision = {"status": "unknown", "person": None, "distance": None, "margin": fused_decision["margin"], "frames_agreed": rank1_agreed}
            else:
                decision = {**fused_decision, "frames_agreed": rank1_agreed}
    else:
        decision = consensus(frame_results)
    person = decision["person"]
    latency_ms = int((perf_counter() - start) * 1000)
    event = None
    log_event = decision["status"] != "unknown"
    if decision["status"] == "unknown":
        event_key = f"{auth.school_id}:{device_id or 'local-web'}"
        now = monotonic()
        log_event = now - _last_unknown_event.get(event_key, 0) >= UNKNOWN_EVENT_INTERVAL_SECONDS
        if log_event:
            _last_unknown_event[event_key] = now
    if log_event:
        event = RecognitionEvent(
            school_id=auth.school_id,
            result=decision["status"],
            person_id=person.id if person else None,
            distance=decision["distance"],
            margin=decision["margin"],
            latency_ms=latency_ms,
        )
        db.add(event)
        db.commit()
        db.refresh(event)

    recorded = False
    already_recorded = False
    if decision["status"] == "recognized" and person is not None:
        today = date.today()
        exists = db.scalar(
            select(Attendance.id).where(
                Attendance.school_id == auth.school_id,
                Attendance.person_id == person.id,
                Attendance.date == today,
            )
        )
        if exists:
            already_recorded = True
        else:
            db.add(
                Attendance(
                    school_id=auth.school_id,
                    person_id=person.id,
                    date=today,
                    distance=decision["distance"],
                    method="face",
                    device_id=device_id,
                )
            )
            try:
                db.commit()
                recorded = True
            except IntegrityError:
                db.rollback()
                already_recorded = True

    return {
        "recognition_id": event.id if event else None,
        "result": decision["status"],
        "person": (
            {
                "id": person.id,
                "external_id": person.external_id,
                "name": person.name,
                "class_name": person.class_name,
            }
            if person
            else None
        ),
        "distance": decision["distance"],
        "margin": decision["margin"],
        "latency_ms": latency_ms,
        "attendance_recorded": recorded,
        "already_recorded_today": already_recorded,
        "frames_agreed": decision["frames_agreed"],
        "frames_total": len(files),
        "frames_valid": len(frame_results),
        "fusion_mode": fusion_mode,
        "illumination_modes": sorted({a.illumination_mode for a in valid_analyses}),
        "reason_code": "recognized" if decision["status"] == "recognized" else "unknown_or_ambiguous",
        "rejection_reasons": rejection_reasons,
    }


@router.get("/attendance")
def get_attendance(
    db: Db,
    auth: Auth,
    day: date = Query(default_factory=date.today),
    class_name: str | None = None,
) -> list[dict]:
    auth.require_scope("read")
    query = (
        select(Attendance, Person)
        .join(Person, Person.id == Attendance.person_id)
        .where(
            Attendance.school_id == auth.school_id,
            Person.school_id == auth.school_id,
            Attendance.date == day,
        )
    )
    if class_name:
        query = query.where(Person.class_name == class_name)
    rows = db.execute(query.order_by(Person.name)).all()
    return [
        {
            "id": record.id,
            "person_id": person.id,
            "name": person.name,
            "class_name": person.class_name,
            "date": record.date,
            "recorded_at": record.recorded_at,
            "distance": record.distance,
            "method": record.method,
            "device_id": record.device_id,
        }
        for record, person in rows
    ]


@router.get("/attendance/export")
def export_attendance(
    db: Db,
    auth: Auth,
    day: date = Query(default_factory=date.today),
    class_name: str | None = None,
) -> StreamingResponse:
    auth.require_scope("read")
    query = (
        select(Attendance, Person)
        .join(Person, Person.id == Attendance.person_id)
        .where(
            Attendance.school_id == auth.school_id,
            Person.school_id == auth.school_id,
            Attendance.date == day,
        )
    )
    if class_name:
        query = query.where(Person.class_name == class_name)
    rows = db.execute(query.order_by(Person.name)).all()
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["matricula", "nome", "turma", "data", "registrado_em", "metodo"])
    def safe(value):
        value = "" if value is None else str(value)
        return "'" + value if value[:1] in {"=", "+", "-", "@", "\t", "\r"} else value
    for record, person in rows:
        writer.writerow([safe(person.external_id), safe(person.name), safe(person.class_name),
                         safe(record.date.isoformat()), safe(record.recorded_at.isoformat()), safe(record.method)])
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="attendance-{day.isoformat()}.csv"'})

