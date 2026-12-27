"""Stress-test face recognition under clean and synthetic adverse conditions.

Evaluates enhancement candidates (adaptive gamma, IAGCWD, mild LAB-CLAHE,
horizontal-flip TTA) strictly in memory on LFW without persisting any images.
Gallery enrollment always uses clean images; queries are degraded to simulate
real-world school camera/lighting variations (dark, backlit, overexposed, blur).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.engine.face_engine import FaceEngine


def degrade_image(image: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    if condition == "clean":
        return image
    f = image.astype(np.float32)
    if condition == "low_light":
        out = f * 0.34
        noise = rng.normal(0, 4.0, size=out.shape).astype(np.float32)
        return np.clip(out + noise, 0, 255).astype(np.uint8)
    if condition == "very_low_light":
        out = f * 0.20
        noise = rng.normal(0, 5.0, size=out.shape).astype(np.float32)
        return np.clip(out + noise, 0, 255).astype(np.uint8)
    if condition == "overexposed":
        out = np.clip((f / 255.0) ** 0.50 * 255.0 * 1.28, 0, 255)
        return out.astype(np.uint8)
    if condition == "backlit":
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - w / 2) / (w * 0.45)) ** 2 + ((yy - h / 2) / (h * 0.45)) ** 2)
        # Bright blown-out background, shadowed face in the middle
        bg_mask = np.clip((dist - 0.55) / 0.55, 0.0, 1.0)[..., None]
        face_dark = f * 0.35
        bg_bright = np.clip(f * 1.6 + 90.0, 0, 255)
        return np.clip(face_dark * (1.0 - bg_mask) + bg_bright * bg_mask, 0, 255).astype(np.uint8)
    if condition == "side_shadow":
        h, w = f.shape[:2]
        ramp = np.linspace(0.22, 1.15, w, dtype=np.float32)[None, :, None]
        return np.clip(f * ramp, 0, 255).astype(np.uint8)
    if condition == "blur_cheap_cam":
        blurred = cv2.GaussianBlur(image, (5, 5), 1.3)
        ok, enc = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 42])
        if ok:
            return cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return blurred
    raise ValueError(f"Unknown condition: {condition}")


def _gamma_lut(gamma: float) -> np.ndarray:
    inv = np.clip(gamma, 0.25, 3.0)
    return np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)


def enhance_adaptive_gamma(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    if 85.0 <= mean_l <= 170.0:
        return image
    target = 128.0
    norm_mean = max(mean_l, 8.0) / 255.0
    gamma = float(np.log(target / 255.0) / np.log(norm_mean))
    gamma = float(np.clip(gamma, 0.42, 1.85))
    l_adj = cv2.LUT(l_ch, _gamma_lut(gamma))
    return cv2.cvtColor(cv2.merge((l_adj, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def enhance_adaptive_gamma_clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    p5, p95 = np.percentile(l_ch, (5, 95))
    low_contrast = (p95 - p5) < 110.0
    if 85.0 <= mean_l <= 170.0 and not low_contrast:
        return image
    if mean_l < 85.0:
        # Mild edge-preserving denoise before lifting shadows to avoid amplifying grain
        l_work = cv2.bilateralFilter(l_ch, d=5, sigmaColor=24, sigmaSpace=24)
        gamma = float(np.clip(np.log(128.0 / 255.0) / np.log(max(mean_l, 8.0) / 255.0), 0.42, 1.0))
        l_work = cv2.LUT(l_work, _gamma_lut(gamma))
    elif mean_l > 170.0:
        gamma = float(np.clip(np.log(135.0 / 255.0) / np.log(min(mean_l, 250.0) / 255.0), 1.0, 1.9))
        l_work = cv2.LUT(l_ch, _gamma_lut(gamma))
    else:
        l_work = l_ch
    if mean_l < 80.0 or low_contrast:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_work = clahe.apply(l_work)
    return cv2.cvtColor(cv2.merge((l_work, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def enhance_iagcwd(image: np.ndarray, alpha_dim: float = 0.75, alpha_bright: float = 0.25) -> np.ndarray:
    """Improved AGCWD (Cao et al., 2018) gated to leave ideal exposures untouched."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    mean_v = float(np.mean(v_ch)) / 255.0
    if 0.34 <= mean_v <= 0.67:
        return image
    is_dimmed = mean_v < 0.34
    work = v_ch if is_dimmed else (255 - v_ch)
    hist = cv2.calcHist([work], [0], None, [256], [0, 256]).ravel()
    pdf = hist / max(float(work.size), 1.0)
    pdf_min, pdf_max = float(pdf.min()), float(pdf.max())
    if pdf_max - pdf_min <= 1e-12:
        return image
    alpha = alpha_dim if is_dimmed else alpha_bright
    pdf_w = pdf_max * (((pdf - pdf_min) / (pdf_max - pdf_min)) ** alpha)
    cdf_w = np.cumsum(pdf_w)
    cdf_w /= max(float(cdf_w[-1]), 1e-12)
    lut = np.empty(256, dtype=np.uint8)
    for i in range(256):
        gamma = max(0.35, 1.0 - float(cdf_w[i]))
        val = int(round(255.0 * ((i / 255.0) ** gamma)))
        lut[i] = max(0, min(255, val))
    enhanced = cv2.LUT(work, lut)
    if not is_dimmed:
        enhanced = 255 - enhanced
    hsv[:, :, 2] = enhanced
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def enhance_face_roi_gamma(aligned_bgr: np.ndarray) -> np.ndarray:
    """Normalize aligned 112x112 face crop using ONLY inner face luminance (immune to backlit backgrounds)."""
    lab = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    inner = l_ch[18:98, 22:90]
    mean_l = float(np.mean(inner))
    if 90.0 <= mean_l <= 165.0:
        return aligned_bgr
    target = 128.0
    gamma = float(np.clip(np.log(target / 255.0) / np.log(max(mean_l, 8.0) / 255.0), 0.38, 1.95))
    l_adj = cv2.LUT(l_ch, _gamma_lut(gamma))
    return cv2.cvtColor(cv2.merge((l_adj, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def extract_embedding(engine: FaceEngine, image: np.ndarray, mode: str, tta_flip: bool) -> np.ndarray | None:
    # Step 1: detect (rescue dark/overexposed scenes with adaptive gamma if needed)
    det_image = image
    if mode in {"adaptive_gamma", "adaptive_gamma_clahe", "iagcwd", "roi_gamma_rescue"}:
        lab_mean = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]))
        if lab_mean < 70.0 or lab_mean > 190.0:
            det_image = enhance_iagcwd(image) if mode == "iagcwd" else enhance_adaptive_gamma(image)

    engine._yunet.setInputSize((det_image.shape[1], det_image.shape[0]))
    _, faces = engine._yunet.detect(det_image)
    if (faces is None or len(faces) == 0) and det_image is image and mode != "baseline":
        rescued = enhance_adaptive_gamma(image)
        engine._yunet.setInputSize((rescued.shape[1], rescued.shape[0]))
        _, faces = engine._yunet.detect(rescued)
        det_image = rescued
    if faces is None or len(faces) == 0:
        return None
    if len(faces) > 1:
        ordered = sorted(faces, key=lambda r: float(r[2] * r[3]), reverse=True)
        if len(faces) > 8 or float(ordered[1][2] * ordered[1][3]) >= float(ordered[0][2] * ordered[0][3]) / 2.5:
            return None
        face = ordered[0]
    else:
        face = faces[0]
    if min(float(face[2]), float(face[3])) < 80:
        return None

    # Step 2: align from original (or chosen enhanced) image
    src_for_align = image
    if mode == "adaptive_gamma":
        src_for_align = enhance_adaptive_gamma(image)
    elif mode == "adaptive_gamma_clahe":
        src_for_align = enhance_adaptive_gamma_clahe(image)
    elif mode == "iagcwd":
        src_for_align = enhance_iagcwd(image)

    if engine._sface is not None:
        aligned = engine._sface.alignCrop(src_for_align, face)
    else:
        aligned = engine._align_auraface(src_for_align, face)

    if mode == "roi_gamma_rescue":
        aligned = enhance_face_roi_gamma(aligned)

    def embed_one(crop: np.ndarray) -> np.ndarray:
        if engine._sface is not None:
            vec = np.asarray(engine._sface.feature(crop), dtype=np.float32).reshape(-1)
        else:
            t = np.ascontiguousarray(np.transpose(crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0, (2, 0, 1))[None, ...])
            vec = np.asarray(engine._auraface.run(None, {engine._auraface.get_inputs()[0].name: t})[0], dtype=np.float32).reshape(-1)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    emb = embed_one(aligned)
    if tta_flip:
        emb_f = embed_one(cv2.flip(aligned, 1))
        emb = emb + emb_f
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
    return emb


def eval_variant(engine: FaceEngine, dataset: Path, model_threshold: float, mode: str, tta_flip: bool, conditions: list[str], max_known: int, rng_seed: int) -> dict:
    rng = random.Random(rng_seed)
    folders = {p.name: sorted(p.glob("*.jpg")) for p in dataset.iterdir() if p.is_dir() and p.name != "_unknown"}
    ids = sorted(rng.sample(sorted(folders), min(max_known, len(folders)))) if max_known > 0 else sorted(folders)
    unk_groups: dict[str, list[Path]] = {}
    for p in (dataset / "_unknown").glob("*.jpg"):
        unk_groups.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
    unk_photos = [rng.choice(unk_groups[k]) for k in sorted(unk_groups)]

    # Always enroll from clean images (using the same mode & tta as runtime).
    gallery: list[tuple[str, np.ndarray]] = []
    queries: list[tuple[str, Path]] = []
    for ident in ids:
        embs = []
        used = set()
        for p in folders[ident]:
            if len(embs) >= 5:
                break
            img = cv2.imread(str(p))
            if img is None:
                continue
            e = extract_embedding(engine, img, mode, tta_flip)
            if e is not None:
                embs.append(e)
                used.add(p)
        if len(embs) >= 3:
            proto = np.mean(np.asarray(embs, dtype=np.float32), axis=0)
            proto /= max(float(np.linalg.norm(proto)), 1e-12)
            gallery.append((ident, proto))
            for p in folders[ident]:
                if p not in used:
                    queries.append((ident, p))
    mat = np.asarray([g[1] for g in gallery], dtype=np.float32)
    names = [g[0] for g in gallery]

    # Pre-load query images to avoid disk I/O jitter
    q_imgs = [(t, cv2.imread(str(p))) for t, p in queries]
    u_imgs = [cv2.imread(str(p)) for p in unk_photos]

    results = {}
    for cond in conditions:
        np_rng = np.random.default_rng(rng_seed + sum(ord(c) for c in cond))
        detected = 0
        r1_ok = 0
        acc_ok = 0
        wrong = 0
        fa = 0
        unk_det = 0
        gen_d = []
        imp_d = []
        lats = []
        for truth, img in q_imgs:
            deg = degrade_image(img, cond, np_rng)
            t0 = time.perf_counter()
            e = extract_embedding(engine, deg, mode, tta_flip)
            lats.append((time.perf_counter() - t0) * 1000)
            if e is None:
                continue
            detected += 1
            dists = 1.0 - np.clip(mat @ e, -1.0, 1.0)
            order = np.argsort(dists)
            top1_d = float(dists[order[0]])
            margin = float(dists[order[1]] - top1_d) if len(order) > 1 else 1.0
            pred = names[int(order[0])]
            t_idx = names.index(truth)
            gen_d.append(float(dists[t_idx]))
            if pred == truth:
                r1_ok += 1
            if top1_d <= model_threshold and margin >= 0.02:
                if pred == truth:
                    acc_ok += 1
                else:
                    wrong += 1
        for img in u_imgs:
            deg = degrade_image(img, cond, np_rng)
            e = extract_embedding(engine, deg, mode, tta_flip)
            if e is None:
                continue
            unk_det += 1
            dists = 1.0 - np.clip(mat @ e, -1.0, 1.0)
            order = np.argsort(dists)
            top1_d = float(dists[order[0]])
            margin = float(dists[order[1]] - top1_d) if len(order) > 1 else 1.0
            imp_d.append(top1_d)
            if top1_d <= model_threshold and margin >= 0.02:
                fa += 1
        total = len(q_imgs)
        results[cond] = {
            "total": total,
            "detected": detected,
            "det_rate": round(detected / total, 4) if total else 0.0,
            "r1_cond": round(r1_ok / detected, 4) if detected else 0.0,
            "acc_e2e": round(acc_ok / total, 4) if total else 0.0,
            "acc_cond": round(acc_ok / detected, 4) if detected else 0.0,
            "wrong": wrong,
            "fa": fa,
            "unk_det": unk_det,
            "gen_p50": round(float(np.median(gen_d)), 4) if gen_d else None,
            "gen_p95": round(float(np.percentile(gen_d, 95)), 4) if gen_d else None,
            "imp_min": round(float(min(imp_d)), 4) if imp_d else None,
            "lat_p50_ms": round(statistics.median(lats), 2) if lats else None,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["SFace", "AuraFace"], default="SFace")
    parser.add_argument("--max-known", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("data/adverse-benchmark.json"))
    args = parser.parse_args()

    settings.face_model = args.model
    settings.require_anti_spoofing = False
    engine = FaceEngine()
    engine.warmup()
    thr = settings.threshold_sface_adult if settings.face_model_key == "sface" else settings.threshold_auraface_adult
    conditions = ["clean", "low_light", "very_low_light", "overexposed", "backlit", "side_shadow", "blur_cheap_cam"]
    variants = [
        ("baseline", False),
        ("adaptive_gamma", False),
        ("adaptive_gamma_clahe", False),
        ("iagcwd", False),
        ("roi_gamma_rescue", False),
        ("baseline", True),
        ("roi_gamma_rescue", True),
        ("adaptive_gamma_clahe", True),
    ]
    report = {"model": args.model, "threshold": thr, "variants": {}}
    for mode, tta in variants:
        key = f"{mode}{'+flip' if tta else ''}"
        res = eval_variant(engine, Path("data/lfw-evaluation"), thr, mode, tta, conditions, args.max_known, 42)
        report["variants"][key] = res
        line = " | ".join(f"{c[:6]}={res[c]['acc_e2e']*100:5.1f}%(d{res[c]['det_rate']*100:4.0f}/FA{res[c]['fa']})" for c in conditions)
        print(f"{key:26s} | {line} | p50={res['clean']['lat_p50_ms']:.1f}ms")
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
