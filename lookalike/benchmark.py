"""Evaluate image retrieval with labelled queries or a same-portrait smoke check."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image, ImageOps

from .assets import CACHE, Gallery, load_encoder, load_gallery
from .search import DEFAULT_CORPUS, TOP_K
from .vision import PhotoError, PortraitEncoder, decode_photo


def retrieval_metrics(ranked: list[str], relevant: set[str]) -> tuple[float, float]:
    first = next((rank for rank, doc_id in enumerate(ranked, 1) if doc_id in relevant), None)
    return len(set(ranked) & relevant) / len(relevant), 1 / first if first else 0.0


def load_cases(gallery: Gallery, path: Path | None) -> list[tuple[Path, set[str]]]:
    ids = set(gallery.previews)
    if path is None:
        return [(portrait, {doc_id}) for doc_id, portrait in gallery.previews.items()]
    rows = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for row in rows:
        file = path.parent / row["image"]
        relevant = set(row["relevant"])
        if not relevant or not relevant <= ids:
            raise ValueError(f"{file}: required IDs must be present in the prepared gallery")
        cases.append((file, relevant))
    if not cases:
        raise ValueError("Provide at least one labelled query image")
    return cases


def evaluate(gallery: Gallery, encoder: PortraitEncoder, path: Path | None) -> dict:
    cases = []
    for query, relevant in load_cases(gallery, path):
        start = perf_counter()
        error_code = None
        ranking = []
        try:
            photo = decode_photo(query.read_bytes())
            if path is None:
                # A held-out JPEG or a different photo is needed for a true visual-relevance benchmark.
                photo = ImageOps.mirror(photo)
                photo.thumbnail((512, 512), Image.Resampling.LANCZOS)
            ranking = [hit.person.id for hit in gallery.index.search(encoder.encode(photo))]
        except PhotoError as error:
            error_code = error.code
        recall, reciprocal_rank = retrieval_metrics(ranking, relevant)
        cases.append({
            "image": query.name, "relevant": sorted(relevant), "ranking": ranking,
            "error": error_code, "recallAt5": recall, "reciprocalRankAt5": reciprocal_rank,
            "latencyMs": round((perf_counter() - start) * 1000, 1),
        })
    return {
        "mode": "labelled" if path else "transformed-gallery-smoke",
        "k": TOP_K,
        "gallerySize": len(gallery.index.people),
        "recallAt5": round(mean(case["recallAt5"] for case in cases), 6),
        "mrrAt5": round(mean(case["reciprocalRankAt5"] for case in cases), 6),
        "failedQueries": sum(case["error"] is not None for case in cases),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        gallery = load_gallery(args.corpus, args.cache)
        report = evaluate(gallery, load_encoder(args.cache), args.queries)
        if args.output:
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline="\n",
            )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
