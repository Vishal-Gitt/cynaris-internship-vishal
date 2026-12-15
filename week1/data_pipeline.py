"""Audit the supplied Kaggle splits and prepare chest X-rays for the model."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

SPLITS = ("train", "val", "test")
CLASS_IDS = {"NORMAL": 0, "PNEUMONIA": 1}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = (224, 224)


@dataclass(frozen=True)
class Sample:
    path: str
    split: str
    label: str
    class_id: int
    sha256: str


def audit_dataset(root: Path) -> list[Sample]:
    """Keep split membership and reject corrupt or overlapping image files."""
    samples: list[Sample] = []
    by_hash: dict[str, Sample] = {}

    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            raise ValueError(f"Missing split folder: {split_dir}")

        for entry in sorted(split_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith((".", "__")) and entry.name not in CLASS_IDS:
                raise ValueError(f"Unexpected class folder: {entry.relative_to(root)}")

        for label, class_id in CLASS_IDS.items():
            class_dir = split_dir / label
            if not class_dir.is_dir():
                raise ValueError(f"Missing class folder: {class_dir}")

            image_paths = sorted(
                path for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not image_paths:
                raise ValueError(f"No supported images in {class_dir.relative_to(root)}")

            for path in image_paths:
                relative = path.relative_to(root).as_posix()
                image_bytes = path.read_bytes()
                try:
                    with Image.open(BytesIO(image_bytes), formats=("JPEG", "PNG")) as image:
                        image.load()
                except (OSError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"Cannot decode {relative}: {exc}") from exc

                digest = sha256(image_bytes).hexdigest()
                previous = by_hash.get(digest)
                if previous and previous.split != split:
                    raise ValueError(f"Identical image across splits: {previous.path} and {relative}")
                if previous and previous.label != label:
                    raise ValueError(
                        f"Identical image with conflicting labels: {previous.path} and {relative}"
                    )

                sample = Sample(relative, split, label, class_id, digest)
                by_hash.setdefault(digest, sample)
                samples.append(sample)

    return samples


def prepare_image(path: Path) -> Image.Image:
    """Return an aspect-preserving, three-channel 224 by 224 image."""
    with Image.open(path, formats=("JPEG", "PNG")) as image:
        oriented = ImageOps.exif_transpose(image)
        rgb = oriented.convert("L").convert("RGB")
        return ImageOps.pad(rgb, IMAGE_SIZE, method=Image.Resampling.BILINEAR)


def write_manifest(path: Path, samples: list[Sample]) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("path", "split", "label", "class_id", "sha256"))
        writer.writerows(
            (sample.path, sample.split, sample.label, sample.class_id, sample.sha256)
            for sample in samples
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted folder containing train, val and test")
    parser.add_argument("--manifest", type=Path, help="Optional new local CSV outside the dataset")
    args = parser.parse_args()

    try:
        if args.manifest and args.manifest.resolve().is_relative_to(args.root.resolve()):
            raise ValueError("Write the manifest outside the dataset folder")
        samples = audit_dataset(args.root)
        if args.manifest:
            write_manifest(args.manifest, samples)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset audit failed: {exc}\n")

    counts = Counter((sample.split, sample.label) for sample in samples)
    for split in SPLITS:
        details = ", ".join(f"{label}={counts[split, label]}" for label in CLASS_IDS)
        print(f"{split}: {details}")
    print(f"Total: {len(samples)} images")


if __name__ == "__main__":
    main()
