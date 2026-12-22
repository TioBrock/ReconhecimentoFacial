"""CLI calibration & camera-readiness report for an authorized adult dataset.

Standalone tool (no frontend). Reads images strictly in memory and never saves
images, crops, or embeddings to disk — only aggregate JSON metrics under data/.

Expected directory layout:
    <dataset>/
        <person_a>/   (at least enrollment_templates + 1 photos; optional enroll_*/probe_* prefixes)
        <person_b>/
        _unknown/     (optional held-out unknown adults, one photo per filename prefix or folder)
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.engine.deepface_engine import FaceEngine

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * p)))])


def _split_person_photos(photos: list[Path], k: int) -> tuple[list[Path], list[Path]]:
    enroll_named = [p for p in photos if p.stem.lower().startswith("enroll")]
    probe_named = [p for p in photos if p.stem.lower().startswith("probe")]
    if len(enroll_named) >= k and probe_named:
        return enroll_named[:k], probe_named
    return photos[:k], photos[k:]


def _recommend_threshold(genuine: list[float], impostor: list[float], default_thr: float) -> dict:
    if not genuine:
        return {"recommended": None, "note": "Sem consultas genuínas válidas."}
    gen_p95 = _pct(genuine, 0.95) or default_thr
    if not impostor:
        return {
            "recommended": round(min(default_thr, max(0.35, gen_p95 + 0.05)), 3),
            "note": "Sem desconhecidos (_unknown) na amostra: mantenha valor conservador até medir falsos aceites.",
        }
    imp_min = min(impostor)
    imp_p5 = _pct(impostor, 0.05) or imp_min
    gap = imp_min - gen_p95
    if gap > 0.04:
        rec = round(min(imp_min - 0.02, gen_p95 + gap * 0.45), 3)
        note = f"Folga razoável (imp_min - gen_p95 = {gap:.3f}). Valide em sessão separada antes de subir em produção."
    else:
        rec = round(max(0.30, min(default_thr, imp_min - 0.03)), 3)
        note = (
            f"Folga apertada (imp_min - gen_p95 = {gap:.3f}). Priorize melhorar iluminação/câmera "
            "em vez de afrouxar o limiar."
        )
    if len(impostor) < 100:
        note += f" Atenção: N_impostor_valid={len(impostor)} é pequeno para estimar FAR < 1%."
    return {"recommended": rec, "note": note, "imp_p5": round(imp_p5, 4)}


def _diagnose_environment(modes: dict[str, int], rejections: dict[str, int], total_queries: int) -> list[str]:
    tips: list[str] = []
    if total_queries <= 0:
        return tips
    total_modes = sum(modes.values())
    if total_modes:
        dark_frac = modes.get("denoise_gamma_clahe", 0) / total_modes
        bright_frac = modes.get("gamma_compress", 0) / total_modes
        if dark_frac > 0.35:
            tips.append(
                f"{dark_frac:.0%} das capturas precisaram de resgate de baixa luz/contraluz; "
                "adicione luz frontal difusa no totem e evite janelas atrás da pessoa."
            )
        if bright_frac > 0.25:
            tips.append(
                f"{bright_frac:.0%} das capturas tiveram luz estourada; "
                "reduza luz direta/exposição da câmera."
            )
    blur = sum(v for k, v in rejections.items() if "borrada" in k.lower())
    small = sum(v for k, v in rejections.items() if "pequeno" in k.lower())
    multi = sum(v for k, v in rejections.items() if "rosto" in k.lower() and ("exatamente" in k.lower() or "mais de um" in k.lower()))
    spoof = sum(v for k, v in rejections.items() if "anti_spoof" in k.lower() or "anti-fraude" in k.lower())
    if blur / total_queries > 0.08:
        tips.append(f"Blur elevado ({blur}/{total_queries}); fixe a câmera e oriente parada de 1 segundo.")
    if small / total_queries > 0.08:
        tips.append(f"Rosto pequeno frequente ({small}/{total_queries}); aproxime a marcação do chão.")
    if multi / total_queries > 0.08:
        tips.append(f"Múltiplos rostos próximos ({multi}/{total_queries}); organize fila única fora do quadro.")
    if spoof / total_queries > 0.10:
        tips.append(
            f"Anti-spoof rejeitou {spoof}/{total_queries} consultas; confirme se são pessoas reais e "
            "verifique luz/reflexo da câmera antes de ajustar ANTI_SPOOF_MIN_SCORE."
        )
    if not tips:
        tips.append("Condições físicas equilibradas nessa amostra (continue testando em dias/horários diferentes).")
    return tips


def evaluate_model(
    model_name: str,
    dataset: Path,
    enrollment_templates: int,
    allow_background_faces: bool,
    with_anti_spoof: bool,
    margin: float,
    default_thr: float,
) -> dict:
    settings.face_model = model_name
    settings.require_anti_spoofing = with_anti_spoof
    engine = FaceEngine()
    engine.warmup()

    folders = {
        p.name: sorted(f for f in p.iterdir() if f.suffix.lower() in EXTENSIONS)
        for p in dataset.iterdir()
        if p.is_dir()
    }
    known_ids = sorted(name for name, photos in folders.items() if name != "_unknown" and photos)
    gallery: list[tuple[str, np.ndarray]] = []
    probes: list[tuple[str, Path]] = []
    enroll_rejects: collections.Counter[str] = collections.Counter()

    for ident in known_ids:
        enroll_paths, probe_paths = _split_person_photos(folders[ident], enrollment_templates)
        embs = []
        for photo in enroll_paths:
            try:
                # Enrollment is always strict (single face).
                an = engine.analyze(photo.read_bytes(), allow_background_faces=False)
                embs.append(np.asarray(an.embedding, dtype=np.float32))
            except (ValueError, RuntimeError) as exc:
                enroll_rejects[str(exc).split(";", 1)[0]] += 1
        if len(embs) >= enrollment_templates and probe_paths:
            proto = np.mean(np.asarray(embs, dtype=np.float32), axis=0)
            proto /= max(float(np.linalg.norm(proto)), 1e-12)
            gallery.append((ident, proto))
            for photo in probe_paths:
                probes.append((ident, photo))

    if not gallery:
        raise RuntimeError(f"Nenhuma identidade completou {enrollment_templates} fotos válidas em {dataset}")

    mat = np.asarray([g[1] for g in gallery], dtype=np.float32)
    names = [g[0] for g in gallery]
    unknown_paths = folders.get("_unknown", [])

    genuine: list[float] = []
    impostor: list[float] = []
    latencies: list[float] = []
    modes: collections.Counter[str] = collections.Counter()
    rejects: collections.Counter[str] = collections.Counter()
    r1_ok = acc_ok = wrong = fa = valid_known = valid_unknown = 0

    for truth, photo in probes:
        t0 = time.perf_counter()
        try:
            an = engine.analyze(photo.read_bytes(), allow_background_faces=allow_background_faces)
        except (ValueError, RuntimeError) as exc:
            rejects[str(exc).split(";", 1)[0]] += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
        modes[an.illumination_mode] += 1
        valid_known += 1
        emb = np.asarray(an.embedding, dtype=np.float32)
        emb /= max(float(np.linalg.norm(emb)), 1e-12)
        dists = 1.0 - np.clip(mat @ emb, -1.0, 1.0)
        order = np.argsort(dists)
        top1_d = float(dists[order[0]])
        top_margin = float(dists[order[1]] - top1_d) if len(order) > 1 else 1.0
        pred = names[int(order[0])]
        genuine.append(float(dists[names.index(truth)]))
        if pred == truth:
            r1_ok += 1
        if top1_d <= default_thr and top_margin >= margin:
            if pred == truth:
                acc_ok += 1
            else:
                wrong += 1

    for photo in unknown_paths:
        t0 = time.perf_counter()
        try:
            an = engine.analyze(photo.read_bytes(), allow_background_faces=allow_background_faces)
        except (ValueError, RuntimeError) as exc:
            rejects[str(exc).split(";", 1)[0]] += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
        modes[an.illumination_mode] += 1
        valid_unknown += 1
        emb = np.asarray(an.embedding, dtype=np.float32)
        emb /= max(float(np.linalg.norm(emb)), 1e-12)
        dists = 1.0 - np.clip(mat @ emb, -1.0, 1.0)
        order = np.argsort(dists)
        top1_d = float(dists[order[0]])
        top_margin = float(dists[order[1]] - top1_d) if len(order) > 1 else 1.0
        impostor.append(top1_d)
        if top1_d <= default_thr and top_margin >= margin:
            fa += 1

    total_known = len(probes)
    total_unknown = len(unknown_paths)
    rec = _recommend_threshold(genuine, impostor, default_thr)
    return {
        "engine": engine.name,
        "model_version": engine.model_version,
        "anti_spoofing_required": with_anti_spoof,
        "allow_background_faces": allow_background_faces,
        "adaptive_illumination": settings.adaptive_illumination,
        "enable_flip_tta": settings.enable_flip_tta,
        "enrollment_templates": enrollment_templates,
        "threshold_tested": default_thr,
        "margin": margin,
        "known_identities": len(gallery),
        "known_queries_total": total_known,
        "known_queries_valid": valid_known,
        "unknown_queries_total": total_unknown,
        "unknown_queries_valid": valid_unknown,
        "rank1_conditional_valid": round(r1_ok / valid_known, 4) if valid_known else None,
        "car_end_to_end": round(acc_ok / total_known, 4) if total_known else None,
        "car_conditional_valid": round(acc_ok / valid_known, 4) if valid_known else None,
        "known_wrong_accepts": wrong,
        "unknown_false_accepts": fa,
        "genuine_distance": {
            "p50": _pct(genuine, 0.50),
            "p95": _pct(genuine, 0.95),
            "max": max(genuine, default=None),
        },
        "impostor_distance": {
            "min": min(impostor, default=None),
            "p5": _pct(impostor, 0.05),
            "p50": _pct(impostor, 0.50),
        },
        "threshold_recommendation": rec,
        "latency_p50_ms": round(statistics.median(latencies), 2) if latencies else None,
        "latency_p95_ms": round(_pct(latencies, 0.95) or 0.0, 2) if latencies else None,
        "illumination_modes": dict(modes),
        "enrollment_rejections": dict(enroll_rejects),
        "query_rejections": dict(rejects),
        "environment_tips": _diagnose_environment(dict(modes), dict(rejects), total_known + total_unknown),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-calibração CLI por câmera/escola (sem frontend).")
    parser.add_argument("dataset", type=Path, help="Diretório com subpastas de voluntários adultos (e opcional _unknown/)")
    parser.add_argument("--models", default="SFace,AuraFace", help="Modelos separados por vírgula (ex.: SFace ou SFace,AuraFace)")
    parser.add_argument("--enrollment-templates", type=int, default=settings.enrollment_min_templates)
    parser.add_argument("--allow-background-faces", action="store_true", default=settings.allow_background_faces)
    parser.add_argument("--no-anti-spoof", action="store_true", help="Desliga MiniFASNet apenas para comparação estática")
    parser.add_argument("--output", type=Path, default=Path("data/camera-calibration-report.json"))
    args = parser.parse_args()

    if not args.dataset.is_dir():
        raise SystemExit(f"Diretório não encontrado: {args.dataset}")

    weights = Path(settings.deepface_home) / ".deepface" / "weights"
    report = {"dataset": str(args.dataset), "results": []}
    for raw_name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if raw_name.lower() == "auraface" and not (weights / "glintr100.onnx").is_file():
            print("Ignorando AuraFace: glintr100.onnx ausente em data/.deepface/weights/.")
            continue
        thr = settings.threshold_sface_adult if raw_name.lower() == "sface" else settings.threshold_auraface_adult
        margin = settings.match_margin_sface if raw_name.lower() == "sface" else settings.match_margin_auraface
        res = evaluate_model(
            model_name=raw_name,
            dataset=args.dataset,
            enrollment_templates=args.enrollment_templates,
            allow_background_faces=args.allow_background_faces,
            with_anti_spoof=not args.no_anti_spoof,
            margin=margin,
            default_thr=thr,
        )
        report["results"].append(res)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
