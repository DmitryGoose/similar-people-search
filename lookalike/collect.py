"""Collect attributed Wikimedia portraits from notable Wikidata humans.

Candidates stay in the ignored cache. Only portraits accepted by the same
YuNet/DINOv2 pipeline may be appended to people.json (see expand).
"""

import argparse
import hashlib
import html
import json
import os
import re
import time
from urllib.error import HTTPError
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, unquote, urlsplit
from urllib.request import Request, urlopen

from .assets import CACHE, write_atomically

GROUPS = {
    "актёр": ["Q33999", "Q10800557"],
    "спортсмен": ["Q937857", "Q3665646", "Q10833314", "Q38111", "Q13382576"],
    "музыкант": ["Q177220", "Q36834", "Q639669", "Q488205"],
    "политик": ["Q82955"],
    "учёный": ["Q901", "Q169470", "Q82594", "Q593644", "Q864503"],
    "писатель": ["Q49757", "Q6625963"],
    "режиссёр": ["Q2526255"],
    "художник": ["Q1028181", "Q1281618"],
}


def reserve_api_slot(interval=8):
    """Share a conservative API rate across collection processes on this machine."""
    clock = CACHE / "collection" / "api-clock"
    clock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(clock, os.O_RDWR | os.O_CREAT)
    with os.fdopen(descriptor, "r+b") as stream:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            stream.seek(0)
            previous = float(stream.read() or b"0")
            slot = max(time.time(), previous + interval)
            stream.seek(0)
            stream.write(str(slot).encode("ascii"))
            stream.truncate()
            stream.flush()
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
    pause_file = clock.with_name("api-pause-until")
    while True:
        pause = float(pause_file.read_text()) if pause_file.exists() else 0
        remaining = max(slot, pause) - time.time()
        if remaining <= 0:
            break
        time.sleep(min(remaining, 30))


def get_json(url, attempts=8):
    for attempt in range(attempts):
        try:
            reserve_api_slot()
            request = Request(url, headers={"User-Agent": "LookAlikeResearch/2.0 (https://github.com/DmitryGoose/similar-people-search; educational dataset collection)", "Accept": "application/json"})
            with urlopen(request, timeout=90) as response:
                return json.load(response)
        except (OSError, ValueError) as error:
            if attempt == attempts - 1:
                raise
            delay = max(65, int(error.headers.get("Retry-After", "65"))) if isinstance(error, HTTPError) and error.code == 429 else 2 ** (attempt + 1)
            if isinstance(error, HTTPError) and error.code == 429:
                write_atomically(CACHE / "collection" / "api-pause-until", str(time.time() + delay).encode("ascii"))
            print(f"Request failed ({error}); retry in {delay}s", flush=True)
            time.sleep(delay)


def plain(value):
    return html.unescape(re.sub(r"<[^>]*>", "", value or "")).strip()


def collect(per_occupation=600, cached_only=False, wikipedia=False, output=None, discovered=None):
    raw_dir = CACHE / "collection"
    raw_dir.mkdir(parents=True, exist_ok=True)
    candidates = {}
    bulk = raw_dir / "bulk.json"
    if not bulk.exists() and not cached_only and not wikipedia and discovered is None:
        occupations = " ".join("wd:" + q for qs in GROUPS.values() for q in qs)
        query = f'''SELECT ?person ?personLabel ?image ?occupation ?links WHERE {{
          {{ SELECT ?person ?image ?occupation ?links WHERE {{
            VALUES ?occupation {{ {occupations} }}
            ?person wdt:P31 wd:Q5; wdt:P106 ?occupation; wdt:P18 ?image; wikibase:sitelinks ?links.
            FILTER(?links >= 20)
          }} ORDER BY DESC(?links) LIMIT 12000 }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
        }}'''
        payload = get_json("https://query.wikidata.org/sparql?" + urlencode({"query": query, "format": "json"}))
        write_atomically(bulk, json.dumps(payload["results"]["bindings"], ensure_ascii=False).encode("utf-8"))
    bulk_rows = json.loads(bulk.read_text(encoding="utf-8")) if bulk.exists() else []
    if wikipedia:
        from .wikipedia import discover
        bulk_rows = discover(get_json)
    if discovered is not None:
        bulk_rows = json.loads(discovered.read_text(encoding="utf-8"))
    for group, occupations in GROUPS.items():
        for occupation in occupations:
            dest = raw_dir / f"{occupation}.json"
            if bulk_rows:
                rows = [r for r in bulk_rows if r["occupation"]["value"].endswith("/" + occupation)][:per_occupation]
            elif dest.exists():
                rows = json.loads(dest.read_text(encoding="utf-8"))
            else:
                if cached_only:
                    continue
                query = f'''SELECT ?person ?personLabel ?image ?links WHERE {{
                  {{ SELECT ?person ?image ?links WHERE {{
                    ?person wdt:P31 wd:Q5; wdt:P106 wd:{occupation}; wdt:P18 ?image; wikibase:sitelinks ?links.
                    FILTER(?links >= 20)
                  }} ORDER BY DESC(?links) LIMIT {int(per_occupation)} }}
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
                }}'''
                payload = get_json("https://query.wikidata.org/sparql?" + urlencode({"query": query, "format": "json"}))
                rows = payload["results"]["bindings"]
                write_atomically(dest, json.dumps(rows, ensure_ascii=False).encode("utf-8"))
                time.sleep(1)
            for row in rows:
                qid = row["person"]["value"].rsplit("/", 1)[-1]
                if qid not in candidates:
                    candidates[qid] = {"id": qid, "name": row["personLabel"]["value"], "occupation": [group], "file": unquote(urlsplit(row["image"]["value"]).path.rsplit("/", 1)[-1])}
                elif group not in candidates[qid]["occupation"]:
                    candidates[qid]["occupation"].append(group)
            print(f"{occupation}: {len(rows)}, unique candidates: {len(candidates)}", flush=True)

    result = []
    values = list(candidates.values())
    file_cache = raw_dir / "files"
    file_cache.mkdir(exist_ok=True)

    def cache_path(title):
        return file_cache / (hashlib.sha256(title.replace("_", " ").encode()).hexdigest() + ".json")

    # Migrate earlier batch responses so a changed candidate order does not
    # trigger repeated attribution requests for the same Commons files.
    for old in raw_dir.glob("commons-*.json"):
        cached = json.loads(old.read_text(encoding="utf-8"))
        for page in cached.get("query", {}).get("pages", {}).values():
            dest = cache_path(page["title"])
            if not dest.exists():
                write_atomically(dest, json.dumps(page, ensure_ascii=False).encode("utf-8"))
    for start in range(0, len(values), 40):
        batch = values[start:start + 40]
        missing = [row for row in batch if not cache_path("File:" + row["file"]).exists()]
        if missing:
            payload = get_json("https://commons.wikimedia.org/w/api.php?" + urlencode({"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|extmetadata|sha1", "iiurlwidth": 500, "titles": "|".join("File:" + row["file"] for row in missing)}))
            pages = {p["title"].replace("_", " "): p for p in payload["query"]["pages"].values()}
            for page in pages.values():
                write_atomically(cache_path(page["title"]), json.dumps(page, ensure_ascii=False).encode("utf-8"))
            for alias in payload["query"].get("normalized", []) + payload["query"].get("redirects", []):
                if alias["to"].replace("_", " ") in pages:
                    write_atomically(cache_path(alias["from"]), json.dumps(pages[alias["to"].replace("_", " ")], ensure_ascii=False).encode("utf-8"))
        pages = {}
        for row in batch:
            title = "File:" + row["file"].replace("_", " ")
            cached = cache_path(title)
            if cached.exists():
                pages[title] = json.loads(cached.read_text(encoding="utf-8"))
        for row in batch:
            page = pages.get("File:" + row["file"].replace("_", " "), {})
            info = page.get("imageinfo", [{}])[0]
            meta = info.get("extmetadata", {})
            license_name = plain(meta.get("LicenseShortName", {}).get("value"))
            if not info.get("url") or not license_name or meta.get("AttributionRequired", {}).get("value") == "true" and not meta.get("Artist", {}).get("value"):
                continue
            # Exclude non-free and unknown licences rather than guessing reuse rights.
            if not (license_name.startswith(("CC BY", "CC0", "Public domain", "PD", "PDM"))):
                continue
            artist = plain(meta.get("Artist", {}).get("value")) or "Автор не указан"
            result.append({
                "id": "W" + row["id"][1:], "name": row["name"], "occupation": row["occupation"], "aliases": [],
                "visualDescription": "Сходство рассчитано по вектору портрета.",
                "sourceTitle": f"Wikimedia Commons — {artist} ({license_name})",
                "sourceUrl": info["descriptionurl"], "portraitUrl": info.get("thumburl", info["url"]),
                "checkedAt": date.today().isoformat(), "imageAuthor": artist,
                "imageLicense": license_name, "imageLicenseUrl": meta.get("LicenseUrl", {}).get("value", "https://commons.wikimedia.org/wiki/Commons:Licensing"),
                "wikidataUrl": "https://www.wikidata.org/wiki/" + row["id"], "commonsSha1": info.get("sha1", ""),
                "imageModification": "Превью уменьшено и перекодировано в JPEG; модель использует выделенную область лица.",
            })
        print(f"Commons: {start + len(batch)}/{len(values)}, attributed: {len(result)}", flush=True)
        write_atomically(output or CACHE / "candidates.json", json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-occupation", type=int, default=600)
    parser.add_argument("--cached-only", action="store_true", help="Use cached Wikidata results without querying Wikidata")
    parser.add_argument("--wikipedia", action="store_true", help="Discover candidates through Wikipedia categories instead of WDQS")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--discovered", type=Path, help="Use a saved discovery checkpoint without requesting Wikidata")
    args = parser.parse_args()
    collect(args.per_occupation, args.cached_only, args.wikipedia, args.output, args.discovered)


if __name__ == "__main__":
    main()
