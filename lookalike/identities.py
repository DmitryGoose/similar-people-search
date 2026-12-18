"""Resolve explicit legacy Wikipedia article links to Wikidata IDs."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit

from .assets import ROOT, write_atomically
from .collect import get_json

IDENTITIES = ROOT / "data" / "legacy-identities.json"


def resolve(baseline, output):
    rows = json.loads(baseline.read_text(encoding="utf-8"))
    result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    groups = defaultdict(dict)
    for row in rows:
        if row["id"] in result:
            continue
        if row.get("articleUrl"):
            parts = urlsplit(row["articleUrl"])
            title = unquote(parts.path.split("/wiki/", 1)[1]).replace("_", " ")
            host = parts.hostname
        elif row.get("aliases"):
            host = "en.wikipedia.org"
            title = next((alias for alias in row["aliases"] if alias.isascii()), row["aliases"][0])
        else:
            continue
        groups[host][title] = row["id"]
    for host, titles in groups.items():
        items = list(titles)
        for start in range(0, len(items), 45):
            batch = items[start:start + 45]
            payload = get_json(f"https://{host}/w/api.php?" + urlencode({"action": "query", "format": "json", "redirects": 1,
                               "prop": "pageprops", "ppprop": "wikibase_item|disambiguation", "titles": "|".join(batch)}))
            query = payload.get("query", {})
            aliases = {r["from"]: r["to"] for r in query.get("normalized", []) + query.get("redirects", [])}
            pages = {p["title"]: p for p in query.get("pages", {}).values()}
            for title in batch:
                canonical = title
                for _ in range(5):
                    canonical = aliases.get(canonical, canonical)
                props = pages.get(canonical, {}).get("pageprops", {})
                if props.get("wikibase_item") and "disambiguation" not in props:
                    result[titles[title]] = props["wikibase_item"]
            print(f"Legacy identities: {len(result)}/{len(rows)}", flush=True)
            write_atomically(output, (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            time.sleep(7)
    write_atomically(output, (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=IDENTITIES)
    args = parser.parse_args()
    resolve(args.baseline, args.output)


if __name__ == "__main__":
    main()
