import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth import Auth, hash_api_key, parse_scopes
from app.storage.database import get_db
from app.storage.models import ApiCredential

router = APIRouter(prefix="/credentials", tags=["credentials"])
Db = Annotated[Session, Depends(get_db)]


class CredentialCreate(BaseModel):
    school_id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="", max_length=128)
    scopes: list[str] = Field(default_factory=lambda: ["read", "enroll", "recognize"])


def _require_master(auth: Auth) -> None:
    if not auth.is_master:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Operação restrita à chave mestra")
    auth.require_scope("admin")


def _credential_json(credential: ApiCredential) -> dict:
    return {
        "id": credential.id,
        "school_id": credential.school_id,
        "label": credential.label,
        "scopes": [scope for scope in credential.scopes.split(",") if scope],
        "active": credential.active,
        "created_at": credential.created_at,
    }


@router.post("", status_code=201)
def create_credential(payload: CredentialCreate, db: Db, auth: Auth) -> dict:
    _require_master(auth)
    school_id = payload.school_id.strip()
    if not school_id:
        raise HTTPException(status_code=422, detail="school_id não pode ficar vazio")
    try:
        scopes, scopes_raw = parse_scopes(payload.scopes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raw_key = "fr_" + secrets.token_urlsafe(32)
    credential = ApiCredential(
        school_id=school_id,
        label=payload.label.strip(),
        key_hash=hash_api_key(raw_key),
        scopes=scopes_raw,
        active=True,
    )
    db.add(credential)
    db.commit()
    db.refresh(credential)
    return {**_credential_json(credential), "scopes": scopes, "api_key": raw_key}


@router.get("")
def list_credentials(
    db: Db,
    auth: Auth,
    school_id: str | None = Query(default=None, max_length=64),
) -> list[dict]:
    _require_master(auth)
    query = select(ApiCredential).order_by(ApiCredential.id)
    if school_id:
        query = query.where(ApiCredential.school_id == school_id)
    return [_credential_json(credential) for credential in db.scalars(query).all()]


@router.delete("/{credential_id}", status_code=204)
def delete_credential(credential_id: int, db: Db, auth: Auth) -> None:
    _require_master(auth)
    credential = db.get(ApiCredential, credential_id)
    if credential is None:
        raise HTTPException(status_code=404, detail="Credencial não encontrada")
    db.delete(credential)
    db.commit()
