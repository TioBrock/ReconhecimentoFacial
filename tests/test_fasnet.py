from types import SimpleNamespace

import numpy as np
import pytest

from app.config import settings
from app.engine.face_engine import FaceEngine


class FakeSession:
    def __init__(self, logits):
        self.logits = np.asarray(logits, dtype=np.float32)
        self.input_shapes = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _outputs, feeds):
        self.input_shapes.append(tuple(feeds["input"].shape))
        return [self.logits]


def _engine_with_sessions(v2, v1se):
    engine = FaceEngine()
    engine._fasnet_v2 = v2
    engine._fasnet_v1se = v1se
    return engine


def test_fasnet_averages_real_class_from_both_onnx_sessions(monkeypatch):
    v2 = FakeSession([[0.0, 4.0, 1.0]])
    v1se = FakeSession([[0.0, 2.0, 0.0]])
    engine = _engine_with_sessions(v2, v1se)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    label, score = engine._fasnet_predict(image, (20, 20, 30, 30))
    assert label == 1
    assert score == pytest.approx(3.0)
    assert v2.input_shapes == [(1, 80, 80, 3)]
    assert v1se.input_shapes == [(1, 80, 80, 3)]

    monkeypatch.setattr(settings, "anti_spoof_min_score", 2.5)
    assert engine._check_fasnet(image, (20, 20, 30, 30)) is True
    monkeypatch.setattr(settings, "anti_spoof_min_score", 3.5)
    assert engine._check_fasnet(image, (20, 20, 30, 30)) is False


def test_fasnet_rejects_spoof_label():
    engine = _engine_with_sessions(FakeSession([[4.0, 0.0, 0.0]]), FakeSession([[3.0, 0.0, 0.0]]))
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    label, score = engine._fasnet_predict(image, (20, 20, 30, 30))
    assert label == 0
    assert score == pytest.approx(3.5)
    assert engine._check_fasnet(image, (20, 20, 30, 30)) is False


def test_fasnet_fails_closed_on_inference_error():
    class BrokenSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _outputs, _feeds):
            raise RuntimeError("onnx failure")

    engine = _engine_with_sessions(BrokenSession(), FakeSession([[0.0, 2.0, 0.0]]))
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="rejecting capture"):
        engine._fasnet_predict(image, (20, 20, 30, 30))


def test_face_engine_rejects_unsupported_model(monkeypatch):
    monkeypatch.setattr(settings, "face_model", "ArcFace")
    engine = FaceEngine()
    with pytest.raises(ValueError, match="FACE_MODEL"):
        _ = engine.name


def test_warmup_reports_missing_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "face_model", "SFace")
    monkeypatch.setattr(settings, "weights_dir", str(tmp_path))
    monkeypatch.setattr(settings, "require_anti_spoofing", False)
    with pytest.raises(RuntimeError, match="scripts/download_models.py"):
        FaceEngine().warmup()
