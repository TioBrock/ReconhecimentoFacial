from types import SimpleNamespace

from app.matching.matcher import classify, consensus


def person(person_id: int = 1, age_group: str = "adult"):
    return SimpleNamespace(id=person_id, age_group=age_group)


def test_clear_match_is_recognized():
    result = classify([(person(), 0.35), (person(2), 0.55)])
    assert result["status"] == "recognized"


def test_small_margin_is_rejected_without_operator():
    result = classify([(person(), 0.40), (person(2), 0.41)])
    assert result["status"] == "unknown"


def test_far_match_is_unknown():
    assert classify([(person(), 1.4)])["status"] == "unknown"


def test_consensus_requires_majority_for_same_person():
    expected = {"status": "recognized", "person": person(), "distance": 0.3, "margin": None}
    other = {"status": "unknown", "person": None, "distance": None, "margin": None}
    result = consensus([expected, expected, other])
    assert result["status"] == "recognized"
    assert result["person"].id == 1


def test_single_candidate_margin_is_json_safe_none():
    assert classify([(person(), 0.3)])["margin"] is None


def test_rank_people_filters_engine_and_version_and_uses_cosine(monkeypatch):
    import numpy as np
    from app.matching.matcher import rank_people, invalidate_embedding_cache
    from app.storage.crypto import encrypt_embedding
    from app.engine.deepface_engine import face_engine

    good = SimpleNamespace(id=11, engine=face_engine.name, model_version=face_engine.model_version,
                           embedding=encrypt_embedding([1.0, 0.0]))
    wrong_version = SimpleNamespace(id=12, engine=face_engine.name, model_version="old",
                                    embedding=encrypt_embedding([0.0, 1.0]))
    owner = SimpleNamespace(id=1, age_group="adult", templates=[good, wrong_version])
    invalidate_embedding_cache()
    result = rank_people([1.0, 0.0], [owner])
    assert len(result) == 1
    assert result[0][0] is owner
    assert result[0][1] == 0.0


def test_matching_aggregation_modes_are_available(monkeypatch):
    from app.config import settings
    from app.matching.matcher import rank_people, invalidate_embedding_cache
    from app.storage.crypto import encrypt_embedding
    from app.engine.deepface_engine import face_engine

    templates = [SimpleNamespace(id=i + 1, engine=face_engine.name, model_version=face_engine.model_version,
        embedding=encrypt_embedding(vector)) for i, vector in enumerate(([1.0, 0.0], [0.8, 0.6]))]
    owner = SimpleNamespace(id=1, age_group="adult", templates=templates)
    outputs = {}
    for mode in ("max", "prototype", "topk_mean"):
        monkeypatch.setattr(settings, "match_aggregation", mode)
        invalidate_embedding_cache()
        outputs[mode] = rank_people([1.0, 0.0], [owner])[0][1]
    assert outputs["max"] <= outputs["topk_mean"]
    assert outputs["prototype"] >= 0


def test_cosine_distance_and_enrollment_intra_threshold(monkeypatch):
    from app.config import settings
    from app.matching.matcher import cosine_distance, enrollment_max_intra_distance_for

    assert cosine_distance([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert abs(cosine_distance([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-6
    monkeypatch.setattr(settings, "face_model", "SFace")
    assert enrollment_max_intra_distance_for() == settings.enrollment_max_intra_distance_sface
    monkeypatch.setattr(settings, "face_model", "AuraFace")
    assert enrollment_max_intra_distance_for() == settings.enrollment_max_intra_distance_auraface

