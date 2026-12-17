import hashlib
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lookalike.assets import Gallery, download, load_gallery
from lookalike.benchmark import retrieval_metrics
from lookalike.prepare import load_portrait, prepare
from lookalike.search import DEFAULT_CORPUS, VectorIndex, load_corpus
from lookalike.server import MAX_BODY, LookAlikeHandler
from lookalike.vision import EMBEDDING_SIZE, PhotoError, PortraitEncoder, decode_photo, face_crop, model_input

PEOPLE = load_corpus()


def sample_image(format_name="PNG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (96, 128), (170, 100, 80)).save(output, format=format_name)
    return output.getvalue()


class VectorTests(unittest.TestCase):
    def test_cosine_normalizes_and_breaks_ties_by_stable_id(self):
        index = VectorIndex([PEOPLE[2], PEOPLE[0], PEOPLE[1]], [[6, 0], [1, 0], [0.5, 0.5]])
        ranked = index.search(np.array([10, 0]), k=3)
        self.assertEqual([hit.person.id for hit in ranked], ["D01", "D03", "D02"])
        self.assertAlmostEqual(ranked[0].score, 1.0)
        self.assertAlmostEqual(ranked[2].score, 2 ** -0.5, places=6)

    def test_invalid_vectors_are_rejected(self):
        with self.assertRaises(ValueError):
            VectorIndex(PEOPLE[:1], [[0.0, 0.0]])
        index = VectorIndex(PEOPLE[:1], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            index.search(np.array([1.0]))
        with self.assertRaises(ValueError):
            index.search(np.array([float("nan"), 0.0]))

    def test_benchmark_counts_missing_relevant_documents(self):
        self.assertEqual(retrieval_metrics(["D03", "D01"], {"D01", "D02"}), (0.5, 0.5))
        self.assertEqual(retrieval_metrics([], {"D01"}), (0.0, 0.0))


class ImageTests(unittest.TestCase):
    def test_valid_upload_is_decoded_and_mime_mismatch_is_rejected(self):
        photo = decode_photo(sample_image(), "image/png")
        self.assertEqual(photo.size, (96, 128))
        with self.assertRaisesRegex(PhotoError, "WebP"):
            decode_photo(sample_image(), "image/jpeg")
        with self.assertRaises(PhotoError):
            decode_photo(b"not an image", "image/png")

    def test_square_face_crop_and_dinov2_input(self):
        photo = decode_photo(sample_image())
        crop = face_crop(photo, np.array([-10, -5, 45, 55]))
        self.assertEqual(crop.width, crop.height)
        self.assertEqual(crop.getpixel((0, 0)), photo.getpixel((0, 0)))
        pixels = model_input(crop)
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertTrue(pixels.flags.c_contiguous)

    def test_encoder_uses_cls_token(self):
        encoder = PortraitEncoder.__new__(PortraitEncoder)
        encoder.lock = Lock()
        encoder.input_name = "pixel_values"
        encoder.model = Mock()
        tokens = np.zeros((1, 197, EMBEDDING_SIZE), dtype=np.float32)
        tokens[0, 0, 8] = 1.0
        tokens[0, 1, 5] = 4.0
        encoder.model.run.return_value = [tokens]
        with patch.object(encoder, "_detect_face", return_value=np.array([10, 10, 55, 55])):
            vector = encoder.encode(decode_photo(sample_image()))
        self.assertEqual(vector.shape, (EMBEDDING_SIZE,))
        self.assertEqual(vector[8], 1)
        self.assertEqual(vector[5], 0)
        self.assertEqual(encoder.model.run.call_args.args[0], ["last_hidden_state"])


class AssetsTests(unittest.TestCase):
    def test_pinned_model_download_validates_sha256_before_caching(self):
        data = b"model content"
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "model.onnx"
            with patch("lookalike.assets.urlopen", return_value=BytesIO(data)):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    download("https://example.com/model", dest, sha256="0" * 64)
                self.assertFalse(dest.exists())
            digest = hashlib.sha256(data).hexdigest()
            with patch("lookalike.assets.urlopen", return_value=BytesIO(data)) as fetch:
                self.assertEqual(download("https://example.com/model", dest, sha256=digest), data)
                self.assertEqual(download("https://example.com/model", dest, sha256=digest), data)
                fetch.assert_called_once()

    def test_prepare_keeps_valid_portraits_and_checks_corpus_revision(self):
        rows = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))[:3]
        encoder = Mock()
        encoder.encode.side_effect = [
            np.ones(EMBEDDING_SIZE, dtype=np.float32),
            PhotoError("FACE_NOT_FOUND", "No face"),
        ]

        def fetch(url, destination, **options):
            if url == rows[1]["portraitUrl"]:
                raise OSError("Archive unavailable")
            return sample_image()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "people.json"
            corpus.write_text(json.dumps(rows), encoding="utf-8")
            with patch("lookalike.prepare.download", side_effect=fetch), patch(
                "lookalike.prepare.load_encoder", return_value=encoder
            ), patch("builtins.print"):
                self.assertEqual(prepare(corpus, root), 1)
            gallery = load_gallery(corpus, root)
            self.assertEqual([person.id for person in gallery.index.people], ["D01"])
            self.assertTrue(gallery.previews["D01"].is_file())
            with np.load(root / "gallery.npz", allow_pickle=False) as index:
                self.assertEqual(index["skipped"].tolist(), ["D02: DOWNLOAD_FAILED", "D03: FACE_NOT_FOUND"])
            rows[0]["name"] = "Updated"
            corpus.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "обновились"):
                load_gallery(corpus, root)

    def test_invalid_cached_portrait_is_downloaded_again(self):
        image = sample_image()
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "portrait.img"
            dest.write_bytes(b"damaged cache")
            with patch("lookalike.assets.urlopen", return_value=BytesIO(image)) as fetch:
                self.assertEqual(load_portrait("https://example.com/portrait", dest).size, (96, 128))
                self.assertEqual(dest.read_bytes(), image)
                fetch.assert_called_once()


class APITests(unittest.TestCase):
    def setUp(self):
        self.encoder = Mock()
        self.encoder.encode.return_value = np.array([0.0, 1.0])
        self.server = SimpleNamespace(
            gallery=Gallery(VectorIndex(PEOPLE[:2], [[1, 0], [0, 1]]), {}),
            encoder=self.encoder,
        )

    def request(self, path, data=b"", method="GET", headers=""):
        raw = f"{method} {path} HTTP/1.0\r\n{headers}\r\n".encode("ascii") + data
        output = BytesIO()
        connection = Mock()
        connection.makefile.return_value = BytesIO(raw)
        connection.sendall.side_effect = output.write
        with patch.object(LookAlikeHandler, "log_message"):
            LookAlikeHandler(connection, ("127.0.0.1", 0), self.server)
        head, body = output.getvalue().split(b"\r\n\r\n", 1)
        return int(head.split()[1]), body

    def upload(self, media_type="image/png", field="image", length=None, image=None):
        boundary = "PortraitTestBoundary42"
        data = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="portrait.png"\r\n'
            f"Content-Type: {media_type}\r\n\r\n"
        ).encode("ascii") + (sample_image() if image is None else image) + f"\r\n--{boundary}--\r\n".encode("ascii")
        headers = (
            f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
            f"Content-Length: {length if length is not None else len(data)}\r\n"
        )
        status, body = self.request("/api/v1/search", data, "POST", headers)
        return status, json.loads(body)

    def test_photo_search_returns_nearest_gallery_records_and_sources(self):
        status, result = self.upload()
        self.assertEqual(status, 200)
        self.assertEqual(result["gallerySize"], 2)
        self.assertEqual([row["personId"] for row in result["results"]], ["D02", "D01"])
        self.assertEqual(result["results"][0]["score"], 1.0)
        self.assertEqual(result["results"][0]["portraitUrl"], "/portraits/D02.jpg")
        self.assertTrue(result["results"][0]["sources"][0]["url"].startswith("https://www.loc.gov/"))
        self.assertIsInstance(self.encoder.encode.call_args.args[0], Image.Image)

    def test_invalid_upload_and_size_are_rejected_before_inference(self):
        self.assertEqual(self.upload(media_type="application/pdf")[0], 400)
        self.assertEqual(self.upload(field="file")[0], 400)
        self.assertEqual(self.upload(image=b"not an image")[0], 400)
        self.assertEqual(self.upload(length=MAX_BODY + 1)[0], 413)
        self.encoder.encode.assert_not_called()

    def test_face_detection_failures_have_distinct_error_codes(self):
        for code in ("FACE_NOT_FOUND", "MULTIPLE_FACES"):
            with self.subTest(code=code):
                self.encoder.encode.side_effect = PhotoError(code, "Try again")
                status, result = self.upload()
                self.assertEqual((status, result["code"]), (422, code))

    def test_only_indexed_portraits_are_served(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            portrait = root / "preview.jpg"
            image = sample_image("JPEG")
            portrait.write_bytes(image)
            self.server.gallery.previews["D01"] = portrait
            self.assertEqual(self.request("/portraits/D01.jpg"), (200, image))
            self.assertEqual(self.request("/portraits/D02.jpg")[0], 404)
            self.assertEqual(self.request("/portraits/../people.json")[0], 404)

    def test_root_serves_original_built_frontend(self):
        with TemporaryDirectory() as directory, patch("lookalike.server.DIST", Path(directory)):
            self.assertEqual(self.request("/")[0], 503)
            (Path(directory) / "index.html").write_text("<html>Original frontend</html>", encoding="utf-8")
            self.assertEqual(self.request("/"), (200, b"<html>Original frontend</html>"))


if __name__ == "__main__":
    unittest.main()
