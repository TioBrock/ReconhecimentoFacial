from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.engine.deepface_engine import face_engine
from app.storage.crypto import decrypt_embedding, encrypt_embedding
from app.storage.database import get_db
from app.storage.models import Attendance, FaceTemplate, PendingFaceTemplate, Person, RecognitionEvent
from app.matching.matcher import cosine_distance, enrollment_max_intra_distance_for, invalidate_embedding_cache

router = APIRouter(prefix="/people", tags=["people"])


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key inválida")


Auth = Annotated[None, Depends(require_api_key)]
Db = Annotated[Session, Depends(get_db)]


class PersonCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    external_id: str | None = Field(default=None, max_length=128)
    age_group: str = Field(default="adult", pattern="^(child|teen|adult)$")
    class_name: str | None = Field(default=None, max_length=128)
    active: bool = True


class PersonPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    external_id: str | None = Field(default=None, max_length=128)
    age_group: str | None = Field(default=None, pattern="^(child|teen|adult)$")
    class_name: str | None = Field(default=None, max_length=128)
    active: bool | None = None
    non_biometric_fallback: bool | None = None


class ConsentGrant(BaseModel):
    guardian_name: str = Field(min_length=2, max_length=200)
    guardian_relation: str = Field(pattern="^(pai|mae|responsavel_legal|titular_adulto)$")
    guardian_verification_method: str = Field(
        pattern="^(assinatura_presencial|govbr|certificado_digital|portal_autenticado)$"
    )
    consent_document_ref: str = Field(min_length=2, max_length=128)
    consent_version: str = Field(default="v1.0", min_length=1, max_length=32)


def has_valid_consent(person: Person) -> bool:
    return person.consent_granted_at is not None and person.consent_revoked_at is None


def person_json(person: Person) -> dict:
    return {
        "id": person.id,
        "external_id": person.external_id,
        "name": person.name,
        "age_group": person.age_group,
        "class_name": person.class_name,
        "active": person.active,
        "consent_valid": has_valid_consent(person),
        "consent_granted_at": person.consent_granted_at,
        "consent_revoked_at": person.consent_revoked_at,
        "consent_version": person.consent_version,
        "consent_document_ref": person.consent_document_ref,
        "guardian_name": person.guardian_name,
        "guardian_relation": person.guardian_relation,
        "guardian_verification_method": person.guardian_verification_method,
        "non_biometric_fallback": person.non_biometric_fallback,
        "face_templates": len(person.templates),
        "face_templates_current_engine": sum(
            template.engine == face_engine.name and template.model_version == face_engine.model_version
            for template in person.templates
        ),
        "created_at": person.created_at,
    }


@router.post("", status_code=201)
def create_person(payload: PersonCreate, db: Db, _: Auth) -> dict:
    if payload.age_group != "adult" and not settings.allow_non_adult_biometrics:
        raise HTTPException(status_code=403, detail="Cadastro de menores está desabilitado")
    person = Person(**payload.model_dump())
    db.add(person)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="external_id já cadastrado") from exc
    db.refresh(person)
    return person_json(person)


@router.get("")
def list_people(db: Db, _: Auth) -> list[dict]:
    people = db.scalars(select(Person).order_by(Person.name)).all()
    return [person_json(person) for person in people]


@router.patch("/{person_id}")
def patch_person(person_id: int, payload: PersonPatch, db: Db, _: Auth) -> dict:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Pessoa não encontrada")
    changes = payload.model_dump(exclude_unset=True)
    if "name" in changes and changes["name"] is not None:
        changes["name"] = changes["name"].strip()
        if not changes["name"]:
            raise HTTPException(status_code=422, detail="Nome não pode ficar vazio")
    if "class_name" in changes and changes["class_name"] is not None:
        changes["class_name"] = changes["class_name"].strip() or None
    if "external_id" in changes and changes["external_id"] is not None:
        changes["external_id"] = changes["external_id"].strip() or None
    next_age = changes.get("age_group", person.age_group)
    if next_age != "adult" and not settings.allow_non_adult_biometrics:
        raise HTTPException(status_code=403, detail="Cadastro biométrico de menores está desabilitado")
    if next_age != "adult" and person.templates and not has_valid_consent(person):
        raise HTTPException(
            status_code=403,
            detail="Registre o consentimento específico do responsável legal antes de classificar como menor com templates ativos",
        )
    for key, value in changes.items():
        setattr(person, key, value)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="external_id já cadastrado") from exc
    db.refresh(person)
    return person_json(person)


@router.post("/{person_id}/consent")
def grant_consent(person_id: int, payload: ConsentGrant, db: Db, _: Auth) -> dict:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Estudante/pessoa não encontrada")
    guardian_name = payload.guardian_name.strip()
    doc_ref = payload.consent_document_ref.strip()
    if not guardian_name or not doc_ref:
        raise HTTPException(status_code=422, detail="Informe o nome do responsável/titular e o protocolo do termo")
    if person.age_group != "adult" and payload.guardian_relation == "titular_adulto":
        raise HTTPException(
            status_code=422,
            detail="Para crianças e adolescentes (LGPD art. 14), o consentimento deve ser registrado por pai, mãe ou responsável legal",
        )
    person.guardian_name = guardian_name
    person.guardian_relation = payload.guardian_relation
    person.guardian_verification_method = payload.guardian_verification_method
    person.consent_document_ref = doc_ref
    person.consent_version = payload.consent_version.strip() or "v1.0"
    person.consent_granted_at = datetime.now(timezone.utc)
    person.consent_revoked_at = None
    db.commit()
    db.refresh(person)
    return person_json(person)


@router.post("/{person_id}/consent/revoke")
def revoke_consent(person_id: int, db: Db, _: Auth) -> dict:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Estudante/pessoa não encontrada")
    person.consent_revoked_at = datetime.now(timezone.utc)
    person.active = False
    person.non_biometric_fallback = True
    db.execute(delete(FaceTemplate).where(FaceTemplate.person_id == person.id))
    db.execute(delete(PendingFaceTemplate).where(PendingFaceTemplate.person_id == person.id))
    db.commit()
    invalidate_embedding_cache()
    db.refresh(person)
    return person_json(person)


@router.post("/{person_id}/faces")
async def enroll_faces(
    person_id: int,
    db: Db,
    _: Auth,
    files: Annotated[list[UploadFile], File()],
    finalize: Annotated[bool, Query()] = False,
    begin: Annotated[bool, Query()] = False,
) -> dict:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Estudante/pessoa não encontrada")
    if person.age_group != "adult":
        if not settings.allow_non_adult_biometrics:
            raise HTTPException(
                status_code=403,
                detail="Cadastro biométrico de menores está desabilitado (ALLOW_NON_ADULT_BIOMETRICS=false)",
            )
        if not has_valid_consent(person):
            raise HTTPException(
                status_code=403,
                detail="Consentimento específico e válido do responsável legal é obrigatório antes da captura biométrica de menores (LGPD art. 14)",
            )
    if not 1 <= len(files) <= 5:
        raise HTTPException(status_code=422, detail="Envie de 1 a 5 imagens")
    if begin:
        db.execute(delete(PendingFaceTemplate).where(PendingFaceTemplate.person_id == person.id,
            PendingFaceTemplate.engine == face_engine.name, PendingFaceTemplate.model_version == face_engine.model_version))
        db.commit()
    try:
        vectors = []
        for upload in files:
            if upload.content_type not in {"image/jpeg", "image/png"}:
                raise ValueError("Use somente JPEG ou PNG")
            content = await upload.read(settings.max_image_bytes + 1)
            if len(content) > settings.max_image_bytes:
                raise ValueError("Cada imagem deve ter no máximo 8 MB")
            vectors.append(await run_in_threadpool(face_engine.analyze, content))
        pending = db.scalars(select(PendingFaceTemplate).where(
            PendingFaceTemplate.person_id == person.id, PendingFaceTemplate.engine == face_engine.name,
            PendingFaceTemplate.model_version == face_engine.model_version)).all()
        previous = [decrypt_embedding(item.embedding) for item in pending]
        proposed = previous + [item.embedding for item in vectors]
        max_intra = enrollment_max_intra_distance_for()
        for i, left in enumerate(proposed):
            for right in proposed[i + 1:]:
                if cosine_distance(left, right) > max_intra:
                    raise ValueError("As fotos parecem pertencer a pessoas diferentes; refaça a sequência")
        new_pending = [PendingFaceTemplate(person_id=person.id, engine=face_engine.name,
            model_version=face_engine.model_version, embedding=encrypt_embedding(item.embedding), quality=item.quality)
            for item in vectors]
        db.add_all(new_pending)
        db.flush()
        if finalize:
            staged = db.scalars(select(PendingFaceTemplate).where(
                PendingFaceTemplate.person_id == person.id, PendingFaceTemplate.engine == face_engine.name,
                PendingFaceTemplate.model_version == face_engine.model_version)).all()
            if len(staged) < settings.enrollment_min_templates:
                raise ValueError(f"O cadastro precisa de pelo menos {settings.enrollment_min_templates} fotos aprovadas")
            db.execute(delete(FaceTemplate).where(FaceTemplate.person_id == person.id,
                FaceTemplate.engine == face_engine.name, FaceTemplate.model_version == face_engine.model_version))
            db.add_all([FaceTemplate(person_id=person.id, engine=item.engine, model_version=item.model_version,
                embedding=item.embedding, quality=item.quality) for item in staged])
            db.execute(delete(PendingFaceTemplate).where(PendingFaceTemplate.person_id == person.id,
                PendingFaceTemplate.engine == face_engine.name, PendingFaceTemplate.model_version == face_engine.model_version))
            person.active = True
        db.commit()
        if finalize:
            invalidate_embedding_cache()
    except RuntimeError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "person_id": person.id,
        "templates_created": len(vectors),
        "quality": round(sum(item.quality for item in vectors) / len(vectors), 3),
        "engine": face_engine.name,
    }


@router.post("/{person_id}/faces/cancel", status_code=204)
def cancel_face_enrollment(person_id: int, db: Db, _: Auth) -> None:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Pessoa não encontrada")
    db.execute(delete(PendingFaceTemplate).where(PendingFaceTemplate.person_id == person.id,
        PendingFaceTemplate.engine == face_engine.name, PendingFaceTemplate.model_version == face_engine.model_version))
    db.commit()


@router.delete("/{person_id}", status_code=204)
def delete_person(person_id: int, db: Db, _: Auth) -> None:
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Pessoa não encontrada")
    db.execute(delete(PendingFaceTemplate).where(PendingFaceTemplate.person_id == person_id))
    db.execute(delete(Attendance).where(Attendance.person_id == person_id))
    db.execute(update(RecognitionEvent).where(RecognitionEvent.person_id == person_id).values(person_id=None))
    db.delete(person)
    db.commit()
    invalidate_embedding_cache()

