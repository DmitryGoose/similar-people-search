"""Discover public people through Wikipedia categories when WDQS is unavailable.

Category membership supplies the broad activity group, not a claim about a
person's complete biography. Wikimedia Commons remains the image authority.
"""

import json
import time
from urllib.parse import quote, urlencode

from .assets import CACHE, write_atomically

CATEGORIES = {
    "Q33999": ["American male film actors", "American film actresses", "Indian male film actors", "Indian film actresses", "British male film actors", "French male film actors", "Japanese male film actors"],
    "Q937857": ["Brazilian men's footballers", "Argentine men's footballers", "English men's footballers", "German men's footballers", "French men's footballers"],
    "Q3665646": ["American men's basketball players", "American women's basketball players"],
    "Q177220": ["American male singers", "American women singers", "English male singers", "English women singers", "Indian male playback singers"],
    "Q82955": ["United States senators", "Members of the European Parliament", "Presidents of the United States", "Presidents of France", "Prime ministers of the United Kingdom"],
    "Q169470": ["American physicists", "German physicists", "Russian physicists", "British physicists", "French physicists"],
    "Q82594": ["American computer scientists", "British computer scientists"],
    "Q593644": ["American chemists", "German chemists", "British chemists"],
    "Q49757": ["American male novelists", "American women novelists", "British male novelists", "Russian male novelists", "French male novelists"],
    "Q2526255": ["American film directors", "Indian film directors", "French film directors"],
    "Q1028181": ["American male painters", "French male painters", "British male painters"],
}


def discover(get_json, limit=200):
    cache = CACHE / "collection" / "wikipedia"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    tasks = [(occupation, categories[i]) for i in range(max(map(len, CATEGORIES.values())))
             for occupation, categories in CATEGORIES.items() if i < len(categories)]
    for occupation, category in tasks:
        dest = cache / (category.replace(" ", "_") + ".json")
        complete = dest.with_name(dest.stem + "-complete.json")
        if complete.exists():
            pages = json.loads(complete.read_text(encoding="utf-8"))
        else:
            if dest.exists():
                pages = json.loads(dest.read_text(encoding="utf-8"))
            else:
                params = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + category,
                      "gcmtype": "page", "gcmnamespace": 0, "gcmlimit": limit, "prop": "pageimages|pageprops", "piprop": "name", "ppprop": "wikibase_item"}
                payload = get_json("https://en.wikipedia.org/w/api.php?" + urlencode(params))
                pages = list(payload.get("query", {}).get("pages", {}).values())
                write_atomically(dest, json.dumps(pages, ensure_ascii=False).encode("utf-8"))
            # pageimages processes at most 50 pages per request for ordinary clients.
            # Fetch every batch explicitly, including pages beyond the first 50.
            enriched = {str(p["pageid"]): p for p in pages if p.get("pageimage")}
            missing = [p for p in pages if not p.get("pageimage")]
            for start in range(0, len(missing), 50):
                time.sleep(7)
                extra = get_json("https://en.wikipedia.org/w/api.php?" + urlencode({"action": "query", "format": "json", "prop": "pageimages|pageprops", "piprop": "name", "pilimit": 50, "ppprop": "wikibase_item", "pageids": "|".join(str(p["pageid"]) for p in missing[start:start+50])}))
                enriched.update(extra.get("query", {}).get("pages", {}))
            pages = list(enriched.values())
            write_atomically(complete, json.dumps(pages, ensure_ascii=False).encode("utf-8"))
            time.sleep(0.5)
        count = 0
        for page in pages:
            if page["title"].startswith(("List of ", "Lists of ", "Index of ", "Timeline of ", "History of ")) or page["title"].endswith("(disambiguation)"):
                continue
            qid = page.get("pageprops", {}).get("wikibase_item")
            image = page.get("pageimage")
            if not qid or not image:
                continue
            count += 1
            rows.append({"person": {"value": "http://www.wikidata.org/entity/" + qid}, "personLabel": {"value": page["title"]},
                         "image": {"value": "https://commons.wikimedia.org/wiki/Special:FilePath/" + quote(image)},
                         "occupation": {"value": "http://www.wikidata.org/entity/" + occupation}})
        print(f"Wikipedia {category}: {len(pages)} pages, {count} illustrated candidates", flush=True)
        write_atomically(CACHE / "wikipedia-discovered.json", json.dumps(rows, ensure_ascii=False).encode("utf-8"))
    return rows
