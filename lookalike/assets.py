"""Local model files and an atomic portrait index built by lookalike.prepare."""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np

from .search import ROOT, VectorIndex, load_corpus
from .vision import EMBEDDING_SIZE, MAX_IMAGE_BYTES, PortraitEncoder

CACHE = ROOT / "data" / "cache"
INDEX_FILE = "gallery.npz"
PIPELINE_VERSION = "yunet-crop-dinov2-gray-v1"
MODEL_FILES = {
    "yunet.onnx": (
        "https://huggingface.co/opencv/opencv_zoo/resolve/d4938dfc9d4ec5d098bfa33e98b3f3345a236586"
        "/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "dinov2-small.onnx": (
        "https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/08c606e3123472a388efa59181b677d428f69bbd"
        "/onnx/model_quantized.onnx",
        "7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62",
    ),
}


def write_atomically(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download(url: str, path: Path, *, sha256: str | None = None, refresh: bool = False) -> bytes:
    if not refresh and path.is_file():
        cached = path.read_bytes()
        if sha256 is None or hashlib.sha256(cached).hexdigest() == sha256:
            return cached
    # The only downloads are public model weights and gallery images.
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; LookAlikeResearch/1.0)"})
    limit = 32 * 1024 * 1024 if sha256 else MAX_IMAGE_BYTES
    with urlopen(request, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Download exceeded size limit: {url}")
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Unexpected model checksum: {url}")
    write_atomically(path, data)
    return data


def model_paths(cache: Path) -> tuple[Path, Path]:
    return cache / "models" / "yunet.onnx", cache / "models" / "dinov2-small.onnx"


def load_encoder(cache: Path) -> PortraitEncoder:
    detector_path, encoder_path = model_paths(cache)
    if not detector_path.is_file() or not encoder_path.is_file():
        raise ValueError("Модели отсутствуют. Выполните python -m lookalike.prepare.")
    return PortraitEncoder(detector_path, encoder_path)


def fingerprint(corpus: Path) -> str:
    digest = hashlib.sha256(PIPELINE_VERSION.encode("ascii"))
    for _, checksum in MODEL_FILES.values():
        digest.update(checksum.encode("ascii"))
    digest.update(corpus.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Gallery:
    index: VectorIndex
    previews: dict[str, Path]


def load_gallery(corpus: Path, cache: Path) -> Gallery:
    people = {person.id: person for person in load_corpus(corpus)}
    index_path = cache / INDEX_FILE
    if not index_path.is_file():
        raise ValueError("Индекс портретов не собран. Выполните python -m lookalike.prepare.")
    with np.load(index_path, allow_pickle=False) as stored:
        if stored["fingerprint"].item() != fingerprint(corpus):
            raise ValueError("Корпус или модель обновились. Повторите python -m lookalike.prepare.")
        ids = stored["ids"].tolist()
        filenames = stored["previews"].tolist()
        vectors = stored["vectors"]
    if (vectors.shape != (len(ids), EMBEDDING_SIZE) or len(filenames) != len(ids)
            or any(doc_id not in people for doc_id in ids)):
        raise ValueError("Индекс повреждён. Повторите python -m lookalike.prepare.")

    previews = {}
    for doc_id, filename in zip(ids, filenames):
        if not re.fullmatch(rf"{re.escape(doc_id)}-[0-9a-f]{{16}}\.jpg", filename):
            raise ValueError("Индекс содержит некорректный путь к портрету.")
        path = cache / "portraits" / filename
        if not path.is_file():
            raise ValueError("Не все портреты доступны локально. Повторите python -m lookalike.prepare.")
        previews[doc_id] = path
    return Gallery(VectorIndex([people[doc_id] for doc_id in ids], vectors), previews)
