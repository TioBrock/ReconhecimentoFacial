"""Prepare a deterministic LFW evaluation split under ignored data/.

The funneled archive is obtained from the source used by scikit-learn's
fetch_lfw_people and checksum-verified. Public benchmark images are not inserted
into the application database or intended for attendance enrollment.
"""
import argparse
import hashlib
import random
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_URL = "https://ndownloader.figshare.com/files/5976015"
ARCHIVE_SHA256 = "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100c"
MIN_IMAGES = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_source(cache: Path) -> Path:
    source = cache / "lfw_funneled"
    if source.is_dir():
        return source
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "lfw-funneled.tgz"
    if not archive.exists() or sha256(archive) != ARCHIVE_SHA256:
        archive.unlink(missing_ok=True)
        print("Baixando o arquivo LFW funneled…")
        urlretrieve(ARCHIVE_URL, archive)
    if sha256(archive) != ARCHIVE_SHA256:
        raise RuntimeError("Hash do arquivo LFW não confere; arquivo mantido fora do split")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(cache, filter="data")
    if not source.is_dir():
        raise RuntimeError("A extração LFW não criou lfw_funneled")
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unknown-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    if not 0.05 <= args.unknown_fraction <= 0.5:
        raise SystemExit("unknown-fraction deve estar entre 0.05 e 0.5")

    source = ensure_source(ROOT / "data" / "lfw-cache" / "lfw_home")
    output = ROOT / "data" / "lfw-evaluation"
    if output.exists():
        raise SystemExit(f"{output} já existe; remova apenas esse diretório gerado antes de recriar")
    identities = []
    images_by_identity = {}
    for folder in sorted(path for path in source.iterdir() if path.is_dir()):
        images = sorted(folder.glob("*.jpg"))
        if len(images) >= MIN_IMAGES:
            identities.append(folder.name)
            images_by_identity[folder.name] = images
    if len(identities) < 10:
        raise SystemExit("Não foram encontrados rostos suficientes no arquivo LFW")
    shuffled = identities.copy()
    random.Random(args.seed).shuffle(shuffled)
    unknown_count = max(1, round(len(identities) * args.unknown_fraction))
    unknown = set(shuffled[:unknown_count])

    for identity in identities:
        destination = output / ("_unknown" if identity in unknown else identity)
        destination.mkdir(parents=True, exist_ok=True)
        for image in images_by_identity[identity]:
            target = destination / (f"{identity}-{image.name}" if identity in unknown else image.name)
            try:
                target.hardlink_to(image)
            except OSError:
                shutil.copy2(image, target)
    known_images = sum(len(images_by_identity[name]) for name in identities if name not in unknown)
    unknown_images = sum(len(images_by_identity[name]) for name in unknown)
    print(f"Known identities: {len(identities) - unknown_count} ({known_images} images)")
    print(f"Held-out unknown identities: {unknown_count} ({unknown_images} images)")
    print(f"Evaluation directory: {output}")


if __name__ == "__main__":
    main()
