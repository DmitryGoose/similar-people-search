"""Download public assets and build the DINOv2 portrait index once."""

import argparse
import hashlib
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .assets import CACHE, INDEX_FILE, MODEL_FILES, PIPELINE_VERSION, download, fingerprint, load_encoder, write_atomically
from .search import DEFAULT_CORPUS, load_corpus
from .vision import EMBEDDING_SIZE, PhotoError, decode_photo
from .quality import DuplicateScreen, portrait_hashes


def load_portrait(url: str, cached_path: Path) -> Image.Image:
    was_cached = cached_path.exists()
    data = download(url, cached_path)
    try:
        return decode_photo(data)
    except PhotoError as error:
        if not was_cached or error.code != "INVALID_IMAGE":
            raise
        return decode_photo(download(url, cached_path, refresh=True))


def prefetched_portraits(people, cache):
    """Overlap a bounded number of public downloads with CPU inference."""
    iterator = iter(people)
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)

    def submit(person):
        url_hash = hashlib.sha256(person.portrait_url.encode("utf-8")).hexdigest()[:16]
        path = cache / "originals" / f"{person.id}-{url_hash}.img"
        return person, pool.submit(load_portrait, person.portrait_url, path)

    try:
        for _ in range(4):
            person = next(iterator, None)
            if person is not None:
                pending.append(submit(person))
        while pending:
            person, future = pending.popleft()
            yield person, future
            following = next(iterator, None)
            if following is not None:
                pending.append(submit(following))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def prepare(corpus: Path, cache: Path, *, min_count=1, max_count=None, index_file=INDEX_FILE) -> int:
    if min_count < 1 or max_count is not None and max_count < min_count:
        raise ValueError("Invalid minimum or maximum corpus size")
    people = load_corpus(corpus)
    revision = fingerprint(corpus)
    for name, (url, checksum) in MODEL_FILES.items():
        print(f"Подготовка модели {name}", flush=True)
        download(url, cache / "models" / name, sha256=checksum)
    encoder = load_encoder(cache)

    pending = prefetched_portraits(people, cache)
    with closing(pending):
        return build_index(corpus, cache, revision, encoder, pending, min_count, max_count, index_file)


def build_index(corpus, cache, revision, encoder, pending, min_count, max_count, index_file):
    ids, previews, vectors = [], [], []
    skipped = []
    screen = DuplicateScreen()
    report = []
    for person, future in pending:
        try:
            photo = future.result()
            exact, perceptual = portrait_hashes(photo)
            duplicate = screen.find(exact, perceptual)
            if duplicate:
                raise PhotoError("DUPLICATE", f"Duplicate of {duplicate}")
            feature_key = hashlib.sha256((exact + PIPELINE_VERSION + repr(MODEL_FILES)).encode()).hexdigest()
            feature_file = cache / "features" / f"{feature_key}.npy"
            if feature_file.exists():
                vector = np.load(feature_file, allow_pickle=False)
                if vector.shape != (EMBEDDING_SIZE,) or not np.isfinite(vector).all() or not np.any(vector):
                    raise ValueError(f"Invalid cached embedding: {feature_file}")
            else:
                vector = encoder.encode(photo)
                with BytesIO() as stream:
                    np.save(stream, vector, allow_pickle=False)
                    write_atomically(feature_file, stream.getvalue())
        except (PhotoError, OSError) as error:
            code = error.code if isinstance(error, PhotoError) else "DOWNLOAD_ERROR"
            skipped.append(f"{person.id}: {code}")
            report.append({"id": person.id, "status": "rejected", "reason": code, "detail": str(error)})
            print(f"  {person.id} пропущен ({code})", flush=True)
            continue
        screen.add(person.id, exact, perceptual)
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
        report.append({"id": person.id, "status": "accepted", "sha256Pixels": exact, "perceptualHash": f"{perceptual:016x}"})
        print(f"  {person.id} готов ({len(ids)})", flush=True)
        if max_count is not None and len(ids) >= max_count:
            break

    write_atomically(cache / "preparation-report.json", json.dumps({"indexed": len(ids), "rejected": len(skipped), "records": report}, ensure_ascii=False, indent=2).encode("utf-8"))
    if len(ids) < min_count:
        raise ValueError(f"Принято {len(ids)} портретов, требуется минимум {min_count}. Предыдущий индекс сохранён.")
    if revision != fingerprint(corpus):
        raise ValueError("Корпус изменился во время индексации. Запустите подготовку заново.")
    with BytesIO() as stream:
        np.savez_compressed(
            stream, ids=np.array(ids), previews=np.array(previews), vectors=np.stack(vectors),
            fingerprint=revision, skipped=np.array(skipped, dtype=str),
        )
        write_atomically(cache / index_file, stream.getvalue())
    return len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--min-count", type=int, default=1)
    args = parser.parse_args()
    try:
        count = prepare(args.corpus, args.cache, min_count=args.min_count)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Подготовка индекса завершилась ошибкой. {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Индекс готов. Портретов: {count}.")


if __name__ == "__main__":
    main()
