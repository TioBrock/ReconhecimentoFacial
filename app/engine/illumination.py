"""Adaptive illumination normalization for adverse school camera conditions.

Ideal exposures are returned untouched to avoid domain shift on pretrained CNNs.
- `adaptive_gamma_lab`: pure LUT-based gamma on LAB L-channel (safe for YuNet
  detection rescue and low-light/overexposed MiniFASNet fallback; no CLAHE).
- `enhance_aligned_face`: applies edge-preserving denoise + adaptive gamma +
  mild CLAHE (`clipLimit=1.5`) strictly on the aligned crop when inner face
  luminance is underexposed, or pure gamma compression when overexposed.
"""
from __future__ import annotations

import cv2
import numpy as np

DARK_DET_THRESHOLD = 70.0
BRIGHT_DET_THRESHOLD = 190.0
DARK_FACE_THRESHOLD = 80.0
BRIGHT_FACE_THRESHOLD = 175.0


def _gamma_lut(gamma: float) -> np.ndarray:
    g = float(np.clip(gamma, 0.35, 2.0))
    return np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], dtype=np.uint8)


def mean_lab_luminance(image_bgr: np.ndarray, inner_only: bool = False) -> float:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    if inner_only and l_ch.shape[0] >= 100 and l_ch.shape[1] >= 100:
        l_ch = l_ch[18:98, 22:90]
    return float(np.mean(l_ch))


def adaptive_gamma_lab(
    image_bgr: np.ndarray,
    *,
    dark_threshold: float = DARK_DET_THRESHOLD,
    bright_threshold: float = BRIGHT_DET_THRESHOLD,
    target_dark: float = 124.0,
    target_bright: float = 138.0,
) -> tuple[np.ndarray, str]:
    """Return (image, mode) using pure gamma on LAB L-channel when outside ideal range."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    if dark_threshold <= mean_l <= bright_threshold:
        return image_bgr, "raw"
    if mean_l < dark_threshold:
        norm_mean = max(mean_l, 8.0) / 255.0
        gamma = float(np.clip(np.log(target_dark / 255.0) / np.log(norm_mean), 0.42, 0.98))
        mode = "gamma_lift"
    else:
        norm_mean = min(mean_l, 250.0) / 255.0
        gamma = float(np.clip(np.log(target_bright / 255.0) / np.log(norm_mean), 1.02, 1.90))
        mode = "gamma_compress"
    l_adj = cv2.LUT(l_ch, _gamma_lut(gamma))
    return cv2.cvtColor(cv2.merge((l_adj, a_ch, b_ch)), cv2.COLOR_LAB2BGR), mode


def enhance_aligned_face(aligned_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    """Normalize an aligned 112x112 face crop using ONLY inner face luminance.

    Leaves well-exposed faces 100% untouched. For dark faces (including backlit
    silhouettes), applies mild bilateral denoise + adaptive gamma + mild CLAHE.
    For overexposed faces, applies pure gamma compression to recover highlights.
    """
    lab = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    inner = l_ch[18:98, 22:90] if (l_ch.shape[0] >= 100 and l_ch.shape[1] >= 100) else l_ch
    mean_l = float(np.mean(inner))
    if DARK_FACE_THRESHOLD <= mean_l <= BRIGHT_FACE_THRESHOLD:
        return aligned_bgr, "raw"
    if mean_l < DARK_FACE_THRESHOLD:
        # Edge-preserving denoise suppresses sensor grain before lifting shadows
        l_work = cv2.bilateralFilter(l_ch, d=5, sigmaColor=24, sigmaSpace=24)
        norm_mean = max(mean_l, 8.0) / 255.0
        gamma = float(np.clip(np.log(124.0 / 255.0) / np.log(norm_mean), 0.42, 0.98))
        l_work = cv2.LUT(l_work, _gamma_lut(gamma))
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_work = clahe.apply(l_work)
        mode = "denoise_gamma_clahe"
    else:
        norm_mean = min(mean_l, 250.0) / 255.0
        gamma = float(np.clip(np.log(136.0 / 255.0) / np.log(norm_mean), 1.02, 1.90))
        l_work = cv2.LUT(l_ch, _gamma_lut(gamma))
        mode = "gamma_compress"
    return cv2.cvtColor(cv2.merge((l_work, a_ch, b_ch)), cv2.COLOR_LAB2BGR), mode
