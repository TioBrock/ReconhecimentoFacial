"""Download/load the configured face model and FasNet into the ignored cache."""
import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine.deepface_engine import face_engine
from app.config import settings


SFACE_MODELS = (
    (
        "face_recognition_sface_2021dec.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    (
        "face_detection_yunet_2026may.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    (
        "glintr100.onnx",
        "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
        "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
    ),
)
FASNET_MODELS = (
    ("2.7_80x80_MiniFASNetV2.onnx", "https://github.com/serengil/deepface_models/releases/download/v1.0/2.7_80x80_MiniFASNetV2.onnx", "2e0b0bdcdaf2ed0e8ceae7a8588a8b029c0f1bf2b15876eee942b68ce51bbb29"),
    ("4_0_0_80x80_MiniFASNetV1SE.onnx", "https://github.com/serengil/deepface_models/releases/download/v1.0/4_0_0_80x80_MiniFASNetV1SE.onnx", "1e2645be6e42759714f19ee23641366cf3d86cba5f169964880894a1fc188275"),
)


def ensure_model(filename: str, url: str, expected_sha256: str) -> None:
    target = Path(settings.deepface_home) / ".deepface" / "weights" / filename
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    actual = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 não confere para {filename}: {actual}")
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["sface", "auraface"], default=None,
                        help="Override FACE_MODEL when downloading weights")
    args = parser.parse_args()
    model_name = (args.model or settings.face_model).lower()
    if model_name in {"sface", "auraface"}:
        selected = SFACE_MODELS[:2] if model_name == "sface" else (SFACE_MODELS[1], SFACE_MODELS[2])
        for filename, url, digest in selected:
            ensure_model(filename, url, digest)
    if settings.require_anti_spoofing:
        for filename, url, digest in FASNET_MODELS:
            ensure_model(filename, url, digest)
    if args.model is None or args.model.lower() == settings.face_model.lower():
        face_engine.warmup()
        print(f"{face_engine.model_version} e os componentes configurados carregados em data/.deepface/weights.")
    else:
        print(f"Pesos para {args.model} verificados em data/.deepface/weights.")


if __name__ == "__main__":
    main()
