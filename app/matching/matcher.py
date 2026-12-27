from functools import lru_cache

import numpy as np

from app.config import settings
from app.engine.face_engine import face_engine
from app.storage.crypto import decrypt_embedding
from app.storage.models import Person


def euclidean(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Tamanho de embedding incompatível")
    return float(np.linalg.norm(np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)))


def cosine_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Tamanho de embedding incompatível")
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12 or not np.isfinite(na) or not np.isfinite(nb):
        raise ValueError("Embedding inválido")
    return 1.0 - float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))


def enrollment_max_intra_distance_for() -> float:
    if face_engine.name == "opencv-sface-yunet":
        return settings.enrollment_max_intra_distance_sface
    if face_engine.name == "onnx-auraface-v1-yunet":
        return settings.enrollment_max_intra_distance_auraface
    raise ValueError(f"Engine facial não suportado: {face_engine.name}")


@lru_cache(maxsize=20000)
def _decoded(template_id: int, ciphertext: bytes) -> tuple[float, ...]:
    return tuple(decrypt_embedding(ciphertext))


def invalidate_embedding_cache() -> None:
    _decoded.cache_clear()


def threshold_for(person: Person) -> float:
    age = person.age_group
    if face_engine.name == "opencv-sface-yunet":
        return {"adult": settings.threshold_sface_adult, "teen": settings.threshold_sface_teen, "child": settings.threshold_sface_child}[age]
    if face_engine.name == "onnx-auraface-v1-yunet":
        return {"adult": settings.threshold_auraface_adult, "teen": settings.threshold_auraface_teen, "child": settings.threshold_auraface_child}[age]
    raise ValueError(f"Engine facial não suportado: {face_engine.name}")


def margin_for() -> float:
    if face_engine.name == "opencv-sface-yunet":
        return settings.match_margin_sface
    if face_engine.name == "onnx-auraface-v1-yunet":
        return settings.match_margin_auraface
    raise ValueError(f"Engine facial não suportado: {face_engine.name}")


def rank_people(query: list[float], people: list[Person]) -> list[tuple[Person, float]]:
    query_vector = np.asarray(query, dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 1e-12 or not np.isfinite(query_norm):
        raise ValueError("Embedding de consulta inválido")
    query_vector /= query_norm
    aggregation = settings.match_aggregation.lower()
    if aggregation not in {"max", "prototype", "topk_mean"}:
        raise ValueError("MATCH_AGGREGATION deve ser max, prototype ou topk_mean")
    ranked: list[tuple[Person, float]] = []
    for person in people:
        vectors = [
            _decoded(template.id, template.embedding)
            for template in person.templates
            if template.engine == face_engine.name and template.model_version == face_engine.model_version
        ]
        if not vectors:
            continue
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        distances = np.sort(1.0 - np.clip(matrix @ query_vector, -1.0, 1.0))
        if aggregation == "prototype":
            prototype = matrix.mean(axis=0)
            prototype /= max(float(np.linalg.norm(prototype)), 1e-12)
            distance = 1.0 - float(np.clip(prototype @ query_vector, -1.0, 1.0))
        elif aggregation == "topk_mean":
            distance = float(distances[:min(2, len(distances))].mean())
        else:
            distance = float(distances[0])
        ranked.append((person, distance))
    return sorted(ranked, key=lambda item: item[1])


def classify(ranked: list[tuple[Person, float]]) -> dict:
    if not ranked:
        return {"status": "unknown", "person": None, "distance": None, "margin": None}
    person, distance = ranked[0]
    margin = ranked[1][1] - distance if len(ranked) > 1 else None
    result = "recognized" if distance <= threshold_for(person) and (margin is None or margin >= margin_for()) else "unknown"
    return {"status": result, "person": person if result == "recognized" else None, "distance": distance, "margin": margin}


def consensus(results: list[dict]) -> dict:
    valid = [result for result in results if result.get("person") is not None and result["status"] == "recognized"]
    required = len(results) // 2 + 1
    votes: dict[int, list[dict]] = {}
    for result in valid:
        votes.setdefault(result["person"].id, []).append(result)
    if not votes:
        return {"status": "unknown", "person": None, "distance": None, "margin": None, "frames_agreed": 0}
    _, rows = max(votes.items(), key=lambda item: len(item[1]))
    if len(rows) < required:
        return {"status": "unknown", "person": None, "distance": None, "margin": None, "frames_agreed": len(rows)}
    return {"status": "recognized", "person": rows[0]["person"], "distance": float(np.mean([r["distance"] for r in rows])), "margin": min((r["margin"] for r in rows if r["margin"] is not None), default=None), "frames_agreed": len(rows)}
