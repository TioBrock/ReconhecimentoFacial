import argparse
import os
from pathlib import Path
import secrets

from cryptography.fernet import Fernet

root = Path(__file__).resolve().parent.parent
env_path = root / ".env"

parser = argparse.ArgumentParser(description="Cria o .env local com segredos e DATABASE_URL")
parser.add_argument(
    "--database-url",
    default=None,
    help=(
        "DATABASE_URL do banco. Para PostgreSQL use "
        "postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require. "
        "Sem esta opção, usa SQLite local em data/attendance.db."
    ),
)
args = parser.parse_args()

if env_path.exists():
    raise SystemExit(".env já existe; não vou sobrescrever segredos existentes")

database_url = (args.database_url or f"sqlite:///{root / 'data' / 'attendance.db'}").strip()
if database_url.startswith("postgres://"):
    database_url = f"postgresql+psycopg://{database_url[len('postgres://'):]}"
elif database_url.startswith("postgresql://"):
    database_url = f"postgresql+psycopg://{database_url[len('postgresql://'):]}"

env_path.write_text(
    "APP_ENV=development\n"
    f"DEFAULT_SCHOOL_ID=default\n"
    "ENABLE_ADMIN_UI=true\n"
    "ENABLE_DOCS=true\n"
    f"API_KEY={secrets.token_urlsafe(32)}\n"
    f"EMBEDDING_ENCRYPTION_KEY={Fernet.generate_key().decode('ascii')}\n"
    f"DATABASE_URL={database_url}\n"
    f"WEIGHTS_DIR={root / 'data' / 'weights'}\n",
    encoding="utf-8",
)
os.chmod(env_path, 0o600)
print(".env criado com API key, chave Fernet e DATABASE_URL. Mantenha esse arquivo fora do Git.")
if database_url.startswith("sqlite"):
    print("Banco local SQLite selecionado. Para PostgreSQL, recrie o .env com --database-url.")
else:
    print("Banco PostgreSQL selecionado. Use a mesma EMBEDDING_ENCRYPTION_KEY no destino dos dados.")
