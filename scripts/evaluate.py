"""Open-set, identity-disjoint LFW engine evaluation. Static portraits do not evaluate liveness."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings
from app.engine.deepface_engine import face_engine
from app.matching.matcher import classify, rank_people
from app.storage.crypto import encrypt_embedding

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def percentile(values: list[float], p: float):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * p)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/evaluation-report.json"))
    parser.add_argument("--max-known-identities", type=int, default=20)
    parser.add_argument("--max-unknown-images", type=int, default=100, help="Identity-disjoint unknown identities; 0 = all")
    parser.add_argument("--enrollment-templates", type=int, default=3)
    parser.add_argument("--thresholds", help="Comma-separated cosine-distance threshold sweep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-background-faces", action="store_true", help="Use the dominant-face recognition mode")
    args = parser.parse_args()
    folders = {p.name: sorted(f for f in p.iterdir() if f.suffix.lower() in EXTENSIONS)
               for p in args.dataset.iterdir() if p.is_dir()}
    identities = sorted(name for name, photos in folders.items() if name != "_unknown" and photos)
    if not identities:
        raise SystemExit("Dataset vazio: precisa de identidades conhecidas.")
    rng = random.Random(args.seed)
    if args.max_known_identities > 0 and len(identities) > args.max_known_identities:
        identities = sorted(rng.sample(identities, args.max_known_identities))
    if args.enrollment_templates < 1:
        raise SystemExit("--enrollment-templates precisa ser pelo menos 1")

    gallery, queries, enrollment_rejections = [], {}, {}
    for person_id, identity in enumerate(identities, 1):
        templates, enrollment_paths = [], set()
        for photo in folders[identity]:
            if len(templates) >= args.enrollment_templates:
                break
            try:
                analysis = face_engine.analyze(photo.read_bytes(), args.allow_background_faces)
                templates.append(SimpleNamespace(id=len(templates)+1, engine=face_engine.name,
                    model_version=face_engine.model_version, embedding=encrypt_embedding(analysis.embedding)))
                enrollment_paths.add(photo)
            except ValueError as exc:
                enrollment_rejections[str(exc)] = enrollment_rejections.get(str(exc), 0) + 1
        if len(templates) == args.enrollment_templates:
            gallery.append(SimpleNamespace(id=person_id, name=identity, age_group="adult", templates=templates))
            queries[identity] = [p for p in folders[identity] if p not in enrollment_paths]
    if not gallery:
        raise SystemExit("Nenhuma identidade conseguiu completar o cadastro de avaliação.")

    unknown_groups = {}
    for photo in folders.get("_unknown", []):
        unknown_groups.setdefault(photo.stem.rsplit("_", 1)[0], []).append(photo)
    unknown_ids = sorted(unknown_groups)
    if args.max_unknown_images > 0:
        unknown_ids = sorted(rng.sample(unknown_ids, min(args.max_unknown_images, len(unknown_ids))))
    rows, latencies = [], []
    def evaluate(photo: Path, truth: str) -> None:
        start = time.perf_counter()
        try:
            analysis = face_engine.analyze(photo.read_bytes(), args.allow_background_faces)
            ranked = rank_people(analysis.embedding, gallery)
            result = classify(ranked)
            distance = ranked[0][1] if ranked else None
            margin = ranked[1][1] - distance if distance is not None and len(ranked) > 1 else None
            predicted = ranked[0][0].name if ranked else None
            true_distance = next((d for person, d in ranked if person.name == truth), None) if truth != "_unknown" else None
            row = {"truth": truth, "predicted_rank1": predicted, "accepted_identity": result["person"].name if result["person"] else None,
                   "recognized": result["status"] == "recognized", "distance": distance, "true_distance": true_distance,
                   "margin": margin, "reject_reason": None}
        except ValueError as exc:
            row = {"truth": truth, "predicted_rank1": None, "accepted_identity": None, "recognized": False,
                   "distance": None, "true_distance": None, "margin": None, "reject_reason": str(exc)}
        row["latency_ms"] = (time.perf_counter() - start) * 1000
        latencies.append(row["latency_ms"])
        rows.append(row)

    for identity in sorted(queries):
        for photo in queries[identity]:
            evaluate(photo, identity)
    for identity in unknown_ids:
        evaluate(rng.choice(unknown_groups[identity]), "_unknown")

    known = [r for r in rows if r["truth"] != "_unknown"]
    unknown = [r for r in rows if r["truth"] == "_unknown"]
    genuine = [r["true_distance"] for r in known if r["true_distance"] is not None]
    impostor = [r["distance"] for r in unknown if r["distance"] is not None]
    default_threshold = (settings.threshold_sface_adult if settings.face_model.lower() == "sface" else
                         settings.threshold_auraface_adult if settings.face_model.lower() == "auraface" else settings.threshold_adult)
    thresholds = ([float(v) for v in args.thresholds.split(",")] if args.thresholds else
                  ([0.25, 0.35, 0.45, 0.50, 0.55, 0.65] if settings.face_model.lower() == "sface" else [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]))
    def accepted(row, threshold):
        return row["distance"] is not None and row["distance"] <= threshold and (row["margin"] is None or row["margin"] >= (settings.match_margin_sface if settings.face_model.lower()=="sface" else settings.match_margin_auraface))
    known_correct = [r for r in known if r["recognized"] and r["accepted_identity"] == r["truth"]]
    unknown_accepts = [r for r in unknown if r["recognized"]]
    known_wrong = [r for r in known if r["recognized"] and r["accepted_identity"] != r["truth"]]
    sweep = [{"threshold": t, "known_correct": sum(accepted(r,t) and r["predicted_rank1"] == r["truth"] for r in known),
              "known_wrong_accepts": sum(accepted(r,t) and r["predicted_rank1"] != r["truth"] for r in known),
              "unknown_accepts": sum(accepted(r,t) for r in unknown)} for t in thresholds]
    tar_far = {}
    for far in (0.01, 0.001):
        reliable = bool(impostor) and (len(impostor) >= int(round(1.0 / far)))
        if impostor:
            budget = int(len(impostor) * far)
            threshold = (sorted(impostor)[budget] - 1e-9) if budget < len(impostor) else max(impostor)
        else:
            threshold = 0.0
        tar_far[f"TAR@FAR={far:g}"] = {
            "tar_end_to_end": sum(d <= threshold for d in genuine) / len(known) if known else None,
            "tar_conditional_valid": sum(d <= threshold for d in genuine) / len(genuine) if genuine else None,
            "far_valid_impostors": sum(d <= threshold for d in impostor) / len(impostor) if impostor else None,
            "far_all_unknowns": sum(d <= threshold for d in impostor) / len(unknown) if unknown else None,
            "threshold": threshold,
            "N_genuine_total": len(known),
            "N_genuine_valid": len(genuine),
            "N_impostor_total": len(unknown),
            "N_impostor_valid": len(impostor),
            "sample_sufficient_for_far": reliable,
        }
    eer_cond_rows = []
    eer_e2e_rows = []
    for threshold in sorted(set(genuine + impostor)):
        far_cond = sum(d <= threshold for d in impostor) / len(impostor) if impostor else 0.0
        fnir_cond = 1.0 - (sum(d <= threshold for d in genuine) / len(genuine) if genuine else 0.0)
        eer_cond_rows.append((abs(far_cond - fnir_cond), (far_cond + fnir_cond) / 2, threshold, far_cond, fnir_cond))
        far_e2e = sum(d <= threshold for d in impostor) / len(unknown) if unknown else 0.0
        fnir_e2e = 1.0 - (sum(d <= threshold for d in genuine) / len(known) if known else 0.0)
        eer_e2e_rows.append((abs(far_e2e - fnir_e2e), (far_e2e + fnir_e2e) / 2, threshold, far_e2e, fnir_e2e))
    eer_cond = min(eer_cond_rows, default=(0, None, None, None, None), key=lambda row: row[0])
    eer_e2e = min(eer_e2e_rows, default=(0, None, None, None, None), key=lambda row: row[0])
    # Also compute a simple identity-disjoint 50/50 split on known/unknown queries
    # for exploratory threshold transfer (calibration -> held-out test).
    cal_known_ids = set(sorted(queries)[: max(1, len(queries) // 2)])
    cal_unk_rows = unknown[: max(1, len(unknown) // 2)]
    test_unk_rows = unknown[max(1, len(unknown) // 2):]
    cal_imp = sorted(r["distance"] for r in cal_unk_rows if r["distance"] is not None)
    holdout_eval = None
    if cal_imp and test_unk_rows:
        cal_threshold = cal_imp[0] - 1e-6
        test_known = [r for r in known if r["truth"] not in cal_known_ids]
        if test_known:
            holdout_eval = {
                "calibration_threshold_zero_fa": cal_threshold,
                "calibration_unknown_n": len(cal_unk_rows),
                "test_known_n": len(test_known),
                "test_unknown_n": len(test_unk_rows),
                "test_known_accepted_correct_e2e": sum(accepted(r, cal_threshold) and r["predicted_rank1"] == r["truth"] for r in test_known) / len(test_known),
                "test_known_wrong_accepts": sum(accepted(r, cal_threshold) and r["predicted_rank1"] != r["truth"] for r in test_known),
                "test_unknown_false_accepts": sum(accepted(r, cal_threshold) for r in test_unk_rows),
                "test_unknown_far": sum(accepted(r, cal_threshold) for r in test_unk_rows) / len(test_unk_rows),
            }
    rejection_reasons = {}
    for row in rows:
        if row["reject_reason"]:
            rejection_reasons[row["reject_reason"]] = rejection_reasons.get(row["reject_reason"], 0) + 1
    report = {"engine": face_engine.name, "model_version": face_engine.model_version,
        "anti_spoofing_required": settings.require_anti_spoofing, "allow_background_faces": args.allow_background_faces,
        "aggregation": settings.match_aggregation, "threshold": default_threshold, "margin": settings.match_margin_sface if settings.face_model.lower()=="sface" else settings.match_margin_auraface,
        "known_queries": len(known), "known_valid_queries": len(genuine),
        "unknown_queries": len(unknown), "unknown_valid_queries": len(impostor),
        "known_identities": len(gallery), "unknown_unique_identities": len(unknown_ids),
        "rank1_accuracy_end_to_end": sum(r["predicted_rank1"] == r["truth"] for r in known) / len(known) if known else None,
        "rank1_accuracy_conditional_valid": sum(r["predicted_rank1"] == r["truth"] for r in known) / len(genuine) if genuine else None,
        "correct_acceptance_rate": len(known_correct) / len(known) if known else None,
        "correct_acceptance_rate_conditional_valid": len(known_correct) / len(genuine) if genuine else None,
        "known_wrong_accepts": len(known_wrong), "false_accepts": len(unknown_accepts),
        "false_accept_rate": len(unknown_accepts) / len(unknown) if unknown else None,
        "known_genuine_distance_p50": percentile(genuine, .5), "known_genuine_distance_p95": percentile(genuine,.95),
        "known_genuine_distance_max": max(genuine, default=None), "unknown_impostor_distance_min": min(impostor, default=None),
        "separation_gap_max_known_to_min_unknown": (min(impostor)-max(genuine)) if genuine and impostor else None,
        "unknown_impostor_distance_p5": percentile(impostor,.05),
        "unknown_impostor_distance_p50": percentile(impostor,.5), "unknown_impostor_distance_p95": percentile(impostor,.95),
        "EER_conditional_valid": {"eer": eer_cond[1], "threshold": eer_cond[2], "FAR": eer_cond[3], "FNIR": eer_cond[4], "N_genuine_valid": len(genuine), "N_impostor_valid": len(impostor)},
        "EER_end_to_end": {"eer": eer_e2e[1], "threshold": eer_e2e[2], "FAR": eer_e2e[3], "FNIR": eer_e2e[4], "N_genuine": len(known), "N_impostor": len(unknown)},
        "calibration_holdout_split": holdout_eval,
        "latency_p50_ms": statistics.median(latencies) if latencies else None, "latency_p95_ms": percentile(latencies,.95),
        "rejection_reasons": rejection_reasons, "enrollment_rejection_reasons": enrollment_rejections,
        "tar_far": tar_far, "threshold_sweep": sweep, "records": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "records"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
