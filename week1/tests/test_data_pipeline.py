import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from data_pipeline import CLASS_IDS, SPLITS, audit_dataset, prepare_image, write_manifest


class DataPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "chest_xray"
        for split_idx, split in enumerate(SPLITS):
            for label, class_id in CLASS_IDS.items():
                directory = self.root / split / label
                directory.mkdir(parents=True)
                Image.new("L", (320, 160), 40 * (split_idx + 1) + class_id).save(directory / "scan.jpg")

    def test_manifest_keeps_split_labels_and_relative_paths(self):
        samples = audit_dataset(self.root)
        self.assertEqual(len(samples), 6)
        self.assertEqual({(row.split, row.label) for row in samples}, {
            (split, label) for split in SPLITS for label in CLASS_IDS
        })
        self.assertEqual({row.label: row.class_id for row in samples}, {"NORMAL": 0, "PNEUMONIA": 1})

        target = self.root.parent / "manifest.csv"
        write_manifest(target, samples)
        with target.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["path"], "train/NORMAL/scan.jpg")
        self.assertEqual(len(rows[0]["sha256"]), 64)
        with self.assertRaises(FileExistsError):
            write_manifest(target, samples)

    def test_rejects_copy_across_splits(self):
        shutil.copyfile(self.root / "train/NORMAL/scan.jpg", self.root / "test/NORMAL/scan.jpg")
        with self.assertRaisesRegex(ValueError, "across splits"):
            audit_dataset(self.root)

    def test_rejects_identical_files_with_two_labels(self):
        shutil.copyfile(self.root / "train/NORMAL/scan.jpg", self.root / "train/PNEUMONIA/scan.jpg")
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            audit_dataset(self.root)

    def test_rejects_corrupt_image(self):
        (self.root / "val/NORMAL/scan.jpg").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Cannot decode val/NORMAL/scan.jpg"):
            audit_dataset(self.root)

    def test_rejects_missing_test_split(self):
        self.root.joinpath("test").rename(self.root / "held_out")
        with self.assertRaisesRegex(ValueError, "Missing split folder"):
            audit_dataset(self.root)

    def test_prepares_rgb_image_without_stretching(self):
        image = prepare_image(self.root / "train/NORMAL/scan.jpg")
        self.assertEqual((image.mode, image.size), ("RGB", (224, 224)))
        self.assertEqual(image.getpixel((112, 0)), (0, 0, 0))
        self.assertEqual(image.getpixel((112, 112)), (40, 40, 40))


if __name__ == "__main__":
    unittest.main()
