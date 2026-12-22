from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.engine.deepface_engine import face_engine


def test_onnx_fasnet_matches_deepface_reference_on_same_yunet_bbox():
    weights = Path(settings.deepface_home) / ".deepface" / "weights"
    image_path = next(Path("data/lfw-evaluation").glob("*/*.jpg"), None)
    required = [weights / "2.7_80x80_MiniFASNetV2.onnx", weights / "4_0_0_80x80_MiniFASNetV1SE.onnx"]
    if image_path is None or not all(path.is_file() for path in required):
        pytest.skip("LFW/FasNet weights are not provisioned")
    face_engine.warmup()
    image = cv2.imread(str(image_path))
    face_engine._yunet.setInputSize((image.shape[1], image.shape[0]))
    _, faces = face_engine._yunet.detect(image)
    if faces is None:
        pytest.skip("Selected LFW image has no YuNet face")
    bbox = tuple(float(value) for value in faces[0][:4])

    from deepface.models.spoofing.onnx.FasNet import Fasnet

    expected_real, expected_score = Fasnet().analyze(image, bbox)
    actual_label, actual_score = face_engine._fasnet_predict(image, bbox)
    assert (actual_label == 1) is expected_real
    assert actual_score == pytest.approx(expected_score, abs=1e-7)
