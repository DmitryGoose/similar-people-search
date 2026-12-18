import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lookalike.assets import INDEX_FILE
from lookalike.prepare import load_portrait, prepare
from lookalike.expand import expand
from lookalike.quality import DuplicateScreen, portrait_hashes
from lookalike.search import DEFAULT_CORPUS
from lookalike.vision import EMBEDDING_SIZE, PhotoError


class QualityTests(unittest.TestCase):
    def test_expansion_excludes_legacy_person_with_another_name(self):
        original = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))[:1]
        duplicate = dict(original[0], id="W23", name="Another language", wikidataUrl="https://www.wikidata.org/wiki/Q23",
                         portraitUrl="https://example.com/duplicate.jpg", sourceUrl="https://example.com/duplicate")
        fresh = dict(original[0], id="W999999", name="A new public person", wikidataUrl="https://www.wikidata.org/wiki/Q999999",
                     portraitUrl="https://example.com/new.jpg", sourceUrl="https://example.com/new")
        encoder = Mock()
        encoder.encode.return_value = np.ones(EMBEDDING_SIZE, dtype=np.float32)
        rng = np.random.default_rng(7)
        images = {}
        for row in original + [fresh]:
            stream = BytesIO()
            Image.fromarray(rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)).save(stream, format="PNG")
            images[row["portraitUrl"]] = stream.getvalue()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus, baseline, candidates, identities = [root / name for name in ("people.json", "baseline.json", "candidates.json", "identities.json")]
            corpus.write_text(json.dumps(original + [duplicate]), encoding="utf-8")
            baseline.write_text(json.dumps(original), encoding="utf-8")
            candidates.write_text(json.dumps([fresh]), encoding="utf-8")
            identities.write_text(json.dumps({original[0]["id"]: "Q23"}), encoding="utf-8")
            with patch("lookalike.expand.IDENTITIES", identities), patch("lookalike.prepare.download", side_effect=lambda url, dest, **kw: images.get(url, b"model")), patch(
                "lookalike.prepare.load_encoder", return_value=encoder
            ), patch("builtins.print"):
                expand(corpus, candidates, root, target=2, baseline=baseline)
            result = json.loads(corpus.read_text(encoding="utf-8"))
            self.assertEqual(result[0], original[0])
            self.assertEqual([r["id"] for r in result], [original[0]["id"], fresh["id"]])

    def test_identical_pixels_with_different_file_encodings_are_duplicates(self):
        rng = np.random.default_rng(10)
        photo = Image.fromarray(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8))
        first = BytesIO()
        second = BytesIO()
        photo.save(first, format="PNG", compress_level=0)
        photo.save(second, format="PNG", compress_level=9)
        self.assertNotEqual(first.getvalue(), second.getvalue())
        hashes = portrait_hashes(Image.open(first))
        screen = DuplicateScreen()
        screen.add("original", *hashes)
        self.assertEqual(screen.find(*portrait_hashes(Image.open(second))), "original")
        different = Image.fromarray(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8))
        self.assertIsNone(screen.find(*portrait_hashes(different)))

    def test_corrupted_cached_image_is_downloaded_again(self):
        stream = BytesIO()
        Image.new("RGB", (100, 120)).save(stream, format="PNG")
        with TemporaryDirectory() as directory:
            cached = Path(directory) / "photo.img"
            cached.write_bytes(b"broken")
            with patch("lookalike.assets.urlopen", return_value=BytesIO(stream.getvalue())) as fetch:
                self.assertEqual(load_portrait("https://example.com/portrait", cached).size, (100, 120))
                self.assertEqual(cached.read_bytes(), stream.getvalue())
                fetch.assert_called_once()

    def test_download_failure_does_not_stop_other_portraits(self):
        rows = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))[:3]
        encoder = Mock()
        encoder.encode.return_value = np.ones(EMBEDDING_SIZE, dtype=np.float32)
        rng = np.random.default_rng(4)
        images = {}
        for row in rows:
            stream = BytesIO()
            Image.fromarray(rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)).save(stream, format="PNG")
            images[row["portraitUrl"]] = stream.getvalue()

        def fetch(url, path, **kwargs):
            if url == rows[1]["portraitUrl"]:
                raise OSError("Archive unavailable")
            return images.get(url, b"model")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "people.json"
            corpus.write_text(json.dumps(rows), encoding="utf-8")
            with patch("lookalike.prepare.download", side_effect=fetch), patch(
                "lookalike.prepare.load_encoder", return_value=encoder
            ), patch("builtins.print"):
                self.assertEqual(prepare(corpus, root), 2)
            report = json.loads((root / "preparation-report.json").read_text(encoding="utf-8"))
            self.assertEqual([r["reason"] for r in report["records"] if r["status"] == "rejected"], ["DOWNLOAD_ERROR"])

    def test_minimum_size_failure_preserves_previous_index(self):
        rows = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))[:1]
        encoder = Mock()
        encoder.encode.side_effect = PhotoError("MULTIPLE_FACES", "Two faces")
        stream = BytesIO()
        Image.new("RGB", (100, 120)).save(stream, format="PNG")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "people.json"
            corpus.write_text(json.dumps(rows), encoding="utf-8")
            index = root / INDEX_FILE
            index.write_bytes(b"previous-index")
            with patch("lookalike.prepare.download", return_value=stream.getvalue()), patch(
                "lookalike.prepare.load_encoder", return_value=encoder
            ), patch("builtins.print"), self.assertRaisesRegex(ValueError, "минимум"):
                prepare(corpus, root, min_count=2000)
            self.assertEqual(index.read_bytes(), b"previous-index")
            report = json.loads((root / "preparation-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["records"][0]["reason"], "MULTIPLE_FACES")


if __name__ == "__main__":
    unittest.main()
