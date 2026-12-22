"""Measure configured engine latency, including optional anti-spoof, on an authorized local image set."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings
from app.engine.deepface_engine import face_engine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, help="directory containing evaluation images")
    parser.add_argument("--allow-background-faces", action="store_true")
    args = parser.parse_args()
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit("Nenhuma imagem JPEG/PNG encontrada.")
    times, rejected, reasons = [], 0, {}
    for path in paths:
        start = time.perf_counter()
        try:
            face_engine.analyze(path.read_bytes(), args.allow_background_faces)
        except ValueError as exc:
            rejected += 1
            reasons[str(exc)] = reasons.get(str(exc), 0) + 1
        times.append((time.perf_counter() - start) * 1000)
    print(json.dumps({"engine": face_engine.name, "model_version": face_engine.model_version,
        "anti_spoofing": settings.require_anti_spoofing, "allow_background_faces": args.allow_background_faces,
        "images": len(times), "rejected": rejected, "rejection_reasons": reasons,
        "p50_ms": statistics.median(times), "p95_ms": sorted(times)[max(0, int(len(times) * .95) - 1)],
        "max_ms": max(times)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
