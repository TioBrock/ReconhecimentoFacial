import numpy as np

from app.engine.illumination import adaptive_gamma_lab, enhance_aligned_face


def test_ideal_exposure_is_returned_untouched():
    ideal = np.full((112, 112, 3), 128, dtype=np.uint8)
    out_det, mode_det = adaptive_gamma_lab(ideal)
    out_face, mode_face = enhance_aligned_face(ideal)
    assert mode_det == "raw"
    assert out_det is ideal
    assert mode_face == "raw"
    assert out_face is ideal


def test_dark_and_overexposed_crops_are_normalized():
    dark = np.full((112, 112, 3), 30, dtype=np.uint8)
    out_dark, mode_dark = enhance_aligned_face(dark)
    assert mode_dark == "denoise_gamma_clahe"
    assert float(out_dark.mean()) > float(dark.mean())

    bright = np.full((112, 112, 3), 235, dtype=np.uint8)
    out_bright, mode_bright = enhance_aligned_face(bright)
    assert mode_bright == "gamma_compress"
    assert float(out_bright.mean()) < float(bright.mean())

    out_det_dark, mode_det_dark = adaptive_gamma_lab(dark)
    assert mode_det_dark == "gamma_lift"
    assert float(out_det_dark.mean()) > float(dark.mean())
