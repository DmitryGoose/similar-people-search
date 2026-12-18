"""Write a metadata-only receipt for a completed 2,000+ portrait index."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .assets import CACHE, MODEL_FILES, PIPELINE_VERSION, fingerprint, load_gallery, write_atomically
from .search import DEFAULT_CORPUS
from .vision import EMBEDDING_SIZE
from .identities import IDENTITIES


def audit(corpus, cache, baseline, minimum=2000):
    rows = json.loads(corpus.read_text(encoding="utf-8"))
    original = json.loads(baseline.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    if any(by_id.get(row["id"]) != row for row in original):
        raise ValueError("An original corpus record was removed or changed")
    gallery = load_gallery(corpus, cache)
    if len(gallery.index.people) < minimum:
        raise ValueError(f"Only {len(gallery.index.people)} accepted portraits, minimum is {minimum}")
    if not np.allclose(np.linalg.norm(gallery.index.vectors, axis=1), 1, atol=1e-5):
        raise ValueError("The index contains unnormalized or invalid vectors")
    original_ids = {r["id"] for r in original}
    indexed_ids = {p.id for p in gallery.index.people}
    legacy = json.loads(IDENTITIES.read_text(encoding="utf-8")) if IDENTITIES.exists() else {}
    seen_people = {legacy[r["id"]] for r in original if r["id"] in legacy}
    for row in rows:
        if row["id"] not in original_ids:
            required = ("imageAuthor", "imageLicense", "imageLicenseUrl", "sourceUrl", "portraitUrl", "wikidataUrl")
            if any(not row.get(key) for key in required):
                raise ValueError(f"Missing image attribution: {row['id']}")
            if row["id"] not in indexed_ids:
                raise ValueError(f"An unvalidated new portrait entered the corpus: {row['id']}")
            qid = row["wikidataUrl"].rsplit("/", 1)[-1]
            if qid in seen_people:
                raise ValueError(f"Duplicate person: {qid}")
            seen_people.add(qid)
    prepared = json.loads((cache / "preparation-report.json").read_text(encoding="utf-8"))
    expansion = json.loads((cache / "expansion-report.json").read_text(encoding="utf-8"))
    if {r["id"] for r in prepared["records"] if r["status"] == "accepted"} != indexed_ids:
        raise ValueError("The preparation report does not describe the current index")
    occupations = Counter()
    for person in gallery.index.people:
        occupations.update(person.occupation)
    return {
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "metadataRecords": len(rows), "indexed": len(indexed_ids),
        "originalRecords": len(original), "originalRecordsPreserved": True,
        "addedValidatedRecords": len(rows) - len(original),
        "pipeline": PIPELINE_VERSION, "embeddingSize": EMBEDDING_SIZE,
        "model": "DINOv2-Base, quantized ONNX, unchanged pinned checkpoint",
        "modelSha256": {name: checksum for name, (_, checksum) in MODEL_FILES.items()},
        "corpusSha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "fingerprint": fingerprint(corpus),
        "qualityChecks": {"method": "automated", "facesRequired": 1, "yunetScoreThreshold": 0.82,
                          "duplicateChecks": ["decoded RGB pixel SHA-256", "63-bit DCT perceptual hash, Hamming distance <= 4"],
                          "manualReview": False},
        "occupations": dict(sorted(occupations.items())), "occupationCountsMayOverlap": True,
        "expansionRejections": dict(Counter(r["reason"] for r in expansion["records"] if r["status"] == "rejected")),
        "excludedOriginalRecords": [r for r in prepared["records"] if r["status"] == "rejected"],
        "accepted": [r for r in prepared["records"] if r["status"] == "accepted"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("data/dataset-report.json"))
    args = parser.parse_args()
    report = audit(args.corpus, args.cache, args.baseline, args.minimum)
    write_atomically(args.output, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k not in ("accepted", "excludedOriginalRecords")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
