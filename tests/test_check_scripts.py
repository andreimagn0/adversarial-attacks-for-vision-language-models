"""CPU tests for the GPU check scripts' example selection (#8, #12). No model loads."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts import check_models, check_preprocess_equivalence
from src.eval import load_subset_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "subset_vqav2.json"


class CheckScriptExampleTests(unittest.TestCase):
    def test_defaults_read_committed_dev_split(self):
        eq = check_preprocess_equivalence.parse_args(["--model", "qwen2.5-vl-3b"])
        cm = check_models.parse_args(["--model", "llava-1.5-7b-4bit"])
        for args in (eq, cm):
            self.assertEqual(args.manifest, "data/subset_vqav2.json")
            self.assertEqual(args.split, "dev")
            self.assertEqual(args.images_dir, "data/images/val2014")
        self.assertIsNone(eq.n)  # all dev examples
        self.assertEqual(cm.n, 10)

    def test_load_examples_selects_manifest_rows_in_order(self):
        if not MANIFEST.exists():
            self.skipTest("data/subset_vqav2.json not present")
        dev = load_subset_manifest(MANIFEST, split="dev")
        with tempfile.TemporaryDirectory() as tmpdir:
            for ex in dev:
                path = Path(tmpdir) / ex.image_filename
                if not path.exists():
                    Image.new("RGB", (8, 6)).save(path, format="JPEG")
            for module, extra, expected in (
                (check_preprocess_equivalence, [], 50),
                (check_preprocess_equivalence, ["--n", "3"], 3),
                (check_models, [], 10),
            ):
                with self.subTest(script=module.__name__, extra=extra):
                    args = module.parse_args(
                        ["--model", "qwen2.5-vl-3b", "--manifest", str(MANIFEST),
                         "--images-dir", tmpdir, *extra]
                    )
                    subset = module.load_examples(args)
                    qids = [subset.get_metadata(i).question_id for i in range(len(subset))]
                    self.assertEqual(qids, [ex.question_id for ex in dev[:expected]])

    def test_missing_images_stop_before_model_load(self):
        if not MANIFEST.exists():
            self.skipTest("data/subset_vqav2.json not present")
        with tempfile.TemporaryDirectory() as tmpdir:
            for module in (check_preprocess_equivalence, check_models):
                with self.subTest(script=module.__name__):
                    args = module.parse_args(
                        ["--model", "qwen2.5-vl-3b", "--manifest", str(MANIFEST),
                         "--images-dir", tmpdir]
                    )
                    with self.assertRaises(SystemExit) as ctx:
                        module.load_examples(args)
                    self.assertIn("--download-images", str(ctx.exception.code))


if __name__ == "__main__":
    unittest.main()
