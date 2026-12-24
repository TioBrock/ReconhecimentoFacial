import argparse
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api.auth import hash_api_key, parse_scopes
from app.storage.database import SessionLocal, engine
from app.storage.migrations import initialize_database
from app.storage.models import ApiCredential


def main() -> None:
    parser = argparse.ArgumentParser(description="Cria credencial de API escopada por escola")
    parser.add_argument("--school-id", required=True, help="ID da escola (UUID no Íris)")
    parser.add_argument("--label", default="", help="Rótulo opcional da credencial")
    parser.add_argument(
        "--scopes",
        default="read,enroll,recognize",
        help="Escopos separados por vírgula: read,enroll,recognize",
    )
    args = parser.parse_args()

    try:
        scopes, scopes_raw = parse_scopes(args.scopes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    school_id = args.school_id.strip()
    if not school_id or len(school_id) > 64:
        raise SystemExit("school-id inválido")

    initialize_database(engine)
    raw_key = "fr_" + secrets.token_urlsafe(32)
    with SessionLocal() as db:
        credential = ApiCredential(
            school_id=school_id,
            label=args.label.strip(),
            key_hash=hash_api_key(raw_key),
            scopes=scopes_raw,
            active=True,
        )
        db.add(credential)
        db.commit()
        db.refresh(credential)
        print(f"Credencial criada: id={credential.id} escola={school_id} escopos={','.join(scopes)}")
        print(f"API_KEY={raw_key}")
        print("Guarde esta chave agora; ela não será exibida novamente.")


if __name__ == "__main__":
    main()
