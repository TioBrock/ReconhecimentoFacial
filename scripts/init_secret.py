from pathlib import Path
import secrets
import os

from cryptography.fernet import Fernet

root = Path(__file__).resolve().parent.parent
env_path = root / ".env"
if env_path.exists():
    raise SystemExit(".env já existe; não vou sobrescrever segredos existentes")
env_path.write_text(
    "APP_ENV=development\n"
    f"DEFAULT_SCHOOL_ID=default\n"
    "ENABLE_ADMIN_UI=true\n"
    "ENABLE_DOCS=true\n"
    f"API_KEY={secrets.token_urlsafe(32)}\n"
    f"EMBEDDING_ENCRYPTION_KEY={Fernet.generate_key().decode('ascii')}\n"
    f"DATABASE_URL=sqlite:///{root / 'data' / 'attendance.db'}\n"
    f"DEEPFACE_HOME={root / 'data'}\n",
    encoding="utf-8",
)
os.chmod(env_path, 0o600)
print(".env criado com API key e chave Fernet. Mantenha esse arquivo fora do Git.")

