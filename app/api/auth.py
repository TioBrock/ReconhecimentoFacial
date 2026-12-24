from dataclasses import dataclass
import hashlib
import hmac
from typing import Annotated, Iterable

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.storage.database import get_db
from app.storage.models import ApiCredential

MASTER_SCOPES = frozenset({"read", "enroll", "recognize", "admin"})
VALID_SCOPES = frozenset({"read", "enroll", "recognize"})


def hash_api_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuthContext:
    school_id: str
    scopes: frozenset[str]
    is_master: bool = False
    credential_id: int | None = None

    def require_scope(self, *required: str) -> None:
        if not any(scope in self.scopes for scope in required):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Credencial sem permissão para esta operação",
            )


def _normalize_school_id(raw: str | None, fallback: str) -> str:
    school_id = (raw or "").strip() or fallback
    if not school_id or len(school_id) > 64:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="X-School-Id inválido")
    return school_id


def require_api_key(
    db: Annotated[Session, Depends(get_db)],
    x_api_key: Annotated[str | None, Header()] = None,
    x_school_id: Annotated[str | None, Header()] = None,
) -> AuthContext:
    if not x_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key inválida")

    if settings.api_key and hmac.compare_digest(x_api_key, settings.api_key):
        school_id = _normalize_school_id(x_school_id, settings.default_school_id)
        return AuthContext(school_id=school_id, scopes=MASTER_SCOPES, is_master=True)

    credential = db.scalar(
        select(ApiCredential).where(
            ApiCredential.key_hash == hash_api_key(x_api_key),
            ApiCredential.active.is_(True),
        )
    )
    if credential is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key inválida")

    requested_school = (x_school_id or "").strip()
    if requested_school and requested_school != credential.school_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Credencial não pertence à escola informada",
        )

    scopes = frozenset(
        scope.strip()
        for scope in (credential.scopes or "").split(",")
        if scope.strip()
    )
    return AuthContext(
        school_id=credential.school_id,
        scopes=scopes,
        is_master=False,
        credential_id=credential.id,
    )


Auth = Annotated[AuthContext, Depends(require_api_key)]


def parse_scopes(raw: Iterable[str] | str) -> tuple[list[str], str]:
    values = [raw] if isinstance(raw, str) else list(raw)
    parsed: list[str] = []
    for value in values:
        for item in str(value).split(","):
            scope = item.strip()
            if scope and scope not in parsed:
                parsed.append(scope)
    if not parsed:
        parsed = ["read", "enroll", "recognize"]
    invalid = [scope for scope in parsed if scope not in VALID_SCOPES]
    if invalid:
        raise ValueError(f"Escopos inválidos: {', '.join(invalid)}")
    return parsed, ",".join(parsed)
