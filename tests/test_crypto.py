from cryptography.fernet import Fernet

from app.config import settings
from app.storage.crypto import decrypt_embedding, encrypt_embedding


def test_embedding_encryption_round_trip(monkeypatch):
    monkeypatch.setattr(settings, "embedding_encryption_key", Fernet.generate_key().decode("ascii"))
    embedding = [0.125, -0.25, 0.5]
    decoded = decrypt_embedding(encrypt_embedding(embedding))
    assert all(abs(before - after) < 1e-6 for before, after in zip(embedding, decoded))
