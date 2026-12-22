import numpy as np
from cryptography.fernet import Fernet, InvalidToken

from app.config import settings


def _fernet() -> Fernet:
    if not settings.embedding_encryption_key:
        raise RuntimeError("EMBEDDING_ENCRYPTION_KEY não configurada")
    return Fernet(settings.embedding_encryption_key.encode("ascii"))


def encrypt_embedding(vector: list[float]) -> bytes:
    raw = np.asarray(vector, dtype=np.float32).tobytes()
    return _fernet().encrypt(raw)


def decrypt_embedding(ciphertext: bytes) -> list[float]:
    try:
        raw = _fernet().decrypt(ciphertext)
    except InvalidToken as exc:
        raise ValueError("Não foi possível descriptografar o vetor") from exc
    return np.frombuffer(raw, dtype=np.float32).tolist()


def generate_key() -> str:
    return Fernet.generate_key().decode("ascii")

