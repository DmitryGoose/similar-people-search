"""Download public assets and build the DINOv2 portrait index once."""

import argparse
import hashlib
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .assets import CACHE, INDEX_FILE, MODEL_FILES, download, fingerprint, load_encoder, write_atomically
from .search import DEFAULT_CORPUS, load_corpus
from .vision import PhotoError, decode_photo


def load_portrait(url: str, cached_path: Path) -> Image.Image:
    was_cached = cached_path.is_file()
    data = download(url, cached_path)
    try:
        return decode_photo(data)
    except PhotoError:
        if not was_cached:
            raise
        fresh_data = download(url, cached_path, refresh=True)
        return decode_photo(fresh_data)


def prepare(corpus: Path, cache: Path) -> int:
    people = load_corpus(corpus)
    revision = fingerprint(corpus)
    for name, (url, checksum) in MODEL_FILES.items():
        print(f"Подготовка модели {name}", flush=True)
        download(url, cache / "models" / name, sha256=checksum)
    encoder = load_encoder(cache)

    ids, previews, vectors = [], [], []
    skipped = []
    for person in people:
        url_hash = hashlib.sha256(person.portrait_url.encode("utf-8")).hexdigest()[:16]
        source_file = cache / "originals" / f"{person.id}-{url_hash}.img"
        try:
            photo = load_portrait(person.portrait_url, source_file)
        except (OSError, ValueError) as error:
            skipped.append(f"{person.id}: DOWNLOAD_FAILED")
            print(f"  {person.id} пропущен (DOWNLOAD_FAILED: {error})", flush=True)
            continue
        except PhotoError as error:
            skipped.append(f"{person.id}: {error.code}")
            print(f"  {person.id} пропущен ({error.code})", flush=True)
            continue
        try:
            vector = encoder.encode(photo)
        except PhotoError as error:
            skipped.append(f"{person.id}: {error.code}")
            print(f"  {person.id} пропущен ({error.code})", flush=True)
            continue
        preview = photo.copy()
        preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
        with BytesIO() as stream:
            preview.save(stream, format="JPEG", quality=88)
            preview_data = stream.getvalue()
        preview_hash = hashlib.sha256(preview_data).hexdigest()[:16]
        filename = f"{person.id}-{preview_hash}.jpg"
        write_atomically(cache / "portraits" / filename, preview_data)
        ids.append(person.id)
        previews.append(filename)
        vectors.append(vector)
        print(f"  {person.id} готов", flush=True)

    if not vectors:
        raise ValueError("В корпусе не удалось закодировать ни одного портрета.")
    if revision != fingerprint(corpus):
        raise ValueError("Корпус изменился во время индексации. Запустите подготовку заново.")
    with BytesIO() as stream:
        np.savez_compressed(
            stream, ids=np.array(ids), previews=np.array(previews), vectors=np.stack(vectors),
            fingerprint=revision, skipped=np.array(skipped, dtype=str),
        )
        write_atomically(cache / INDEX_FILE, stream.getvalue())
    return len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        count = prepare(args.corpus, args.cache)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Подготовка индекса завершилась ошибкой. {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Индекс готов. Портретов: {count}.")


if __name__ == "__main__":
    main()
