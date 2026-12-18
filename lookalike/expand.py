"""Append only validated candidates, preserving every original corpus record."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

from .assets import CACHE, write_atomically
from .prepare import prepare
from .search import DEFAULT_CORPUS
from .identities import IDENTITIES


def expand(corpus, candidates, cache, target, baseline=None):
    original_bytes = corpus.read_bytes()
    original = json.loads(original_bytes)
    additions = json.loads(candidates.read_text(encoding="utf-8"))
    if baseline is not None:
        current = {row["id"]: row for row in original}
        preserved = json.loads(baseline.read_text(encoding="utf-8"))
        if any(current.get(row["id"]) != row for row in preserved):
            raise ValueError("Baseline records were changed or removed")
        baseline_ids = {row["id"] for row in preserved}
        additions = [row for row in original if row["id"] not in baseline_ids] + additions
        original = preserved
    groups = defaultdict(deque)
    for row in additions:
        groups[row["occupation"][0]].append(row)
    additions = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                additions.append(group.popleft())
    known_ids = {r["id"] for r in original}
    known_names = {name.casefold() for r in original for name in [r["name"], *r.get("aliases", [])]}
    known_sources = {r["sourceUrl"] for r in original}
    legacy = json.loads(IDENTITIES.read_text(encoding="utf-8")) if IDENTITIES.exists() else {}
    known_people = {r.get("wikidataUrl", "").rsplit("/", 1)[-1] or legacy.get(r["id"], "") for r in original} - {""}
    combined = list(original)
    for row in additions:
        qid = row.get("wikidataUrl", "").rsplit("/", 1)[-1]
        if row["id"] in known_ids or row["name"].casefold() in known_names or row["sourceUrl"] in known_sources or qid and qid in known_people:
            continue
        combined.append(row)
        known_ids.add(row["id"])
        known_names.add(row["name"].casefold())
        known_sources.add(row["sourceUrl"])
        if qid:
            known_people.add(qid)
    staging = cache / "expanded-candidates.json"
    write_atomically(staging, json.dumps(combined, ensure_ascii=False, indent=2).encode("utf-8"))
    # Candidate index has a different fingerprint and is kept separate from the live index.
    live_index = cache / "gallery.npz"
    backup = live_index.read_bytes() if live_index.exists() else None
    report_backups = {name: (cache / name).read_bytes() if (cache / name).exists() else None
                      for name in ("preparation-report.json", "expansion-report.json")}
    try:
        prepare(staging, cache, min_count=target, max_count=target, index_file="candidate-gallery.npz")
        report = json.loads((cache / "preparation-report.json").read_text(encoding="utf-8"))
        accepted = {r["id"] for r in report["records"] if r["status"] == "accepted"}
        final = original + [r for r in combined[len(original):] if r["id"] in accepted]
        write_atomically(cache / "expansion-report.json", json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
        write_atomically(corpus, (json.dumps(final, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        prepare(corpus, cache, min_count=target)
    except BaseException:
        write_atomically(corpus, original_bytes)
        # Keep the previous live index usable if collection did not reach the target.
        if backup is not None:
            write_atomically(live_index, backup)
        else:
            live_index.unlink(missing_ok=True)
        for name, data in report_backups.items():
            if data is None:
                (cache / name).unlink(missing_ok=True)
            else:
                write_atomically(cache / name, data)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--candidates", type=Path, default=CACHE / "candidates.json")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--target", type=int, default=2200)
    parser.add_argument("--baseline", type=Path, help="Preserve this baseline and re-screen previously appended candidates")
    args = parser.parse_args()
    expand(args.corpus, args.candidates, args.cache, args.target, args.baseline)


if __name__ == "__main__":
    main()
