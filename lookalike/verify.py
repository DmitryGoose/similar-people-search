"""Run real-model HTTP smoke checks on a prepared local gallery.

Self-retrieval proves that indexing and the upload pipeline agree. It does
not measure human judgements of visual resemblance on independent photos.
"""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from threading import Thread
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .assets import CACHE, load_encoder, load_gallery
from .search import DEFAULT_CORPUS
from .server import LookAlikeServer
from .vision import EMBEDDING_SIZE, decode_photo, face_crop


def upload(url, data, content_type="image/jpeg"):
    boundary = "LookAlikeVerificationBoundary"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="portrait.jpg"\r\n'
            f'Content-Type: {content_type}\r\n\r\n').encode() + data + f"\r\n--{boundary}--\r\n".encode()
    request = Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urlopen(request, timeout=90) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def verify(corpus, cache, samples=20):
    gallery = load_gallery(corpus, cache)
    encoder = load_encoder(cache)
    cases = []
    positions = np.linspace(0, len(gallery.index.people) - 1, min(samples, len(gallery.index.people)), dtype=int)
    with LookAlikeServer(("127.0.0.1", 0), gallery, encoder) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/api/v1/search"
        try:
            try:
                with urlopen(url.removesuffix("/api/v1/search") + "/", timeout=10) as response:
                    frontend_status = response.status
                    frontend_ok = frontend_status == 200 and "text/html" in response.headers.get("Content-Type", "")
            except HTTPError as error:
                frontend_status, frontend_ok = error.code, False
            for position in positions:
                person = gallery.index.people[position]
                key = hashlib.sha256(person.portrait_url.encode()).hexdigest()[:16]
                data = (cache / "originals" / f"{person.id}-{key}.img").read_bytes()
                photo = decode_photo(data)
                stream = BytesIO()
                photo.save(stream, format="JPEG", quality=95)
                start = perf_counter()
                status, result = upload(url, stream.getvalue())
                elapsed = round((perf_counter() - start) * 1000, 1)
                ids = [r["personId"] for r in result.get("results", [])]
                ok = status == 200 and len(ids) == 5 and person.id in ids and result["gallerySize"] == len(gallery.index.people)
                cases.append({"id": person.id, "status": status, "ranking": ids, "selfInTop5": person.id in ids, "passed": ok, "latencyMs": elapsed})
                print(f"{person.id}: {status}, self in Top-5: {person.id in ids}, {elapsed} ms", flush=True)
            preview_ok = False
            if result.get("results"):
                preview_url = url.removesuffix("/api/v1/search") + result["results"][0]["portraitUrl"]
                with urlopen(preview_url, timeout=10) as response:
                    preview_ok = response.status == 200 and decode_photo(response.read(), "image/jpeg").width > 0
            invalid_status, invalid = upload(url, b"broken image")
            # Two visible face crops form a real detector negative case without saving an image.
            crop = face_crop(photo, encoder._detect_face(photo)).resize((256, 256))
            composite = Image.new("RGB", (600, 300), "white")
            composite.paste(crop, (15, 20))
            composite.paste(crop, (320, 20))
            stream = BytesIO()
            composite.save(stream, format="JPEG")
            multi_status, multi = upload(url, stream.getvalue())
        finally:
            server.shutdown()
            thread.join()
    negative = {
        "invalidImage": {"status": invalid_status, "code": invalid.get("code"), "passed": invalid_status == 400 and invalid.get("code") == "INVALID_IMAGE"},
        "multipleFaces": {"status": multi_status, "code": multi.get("code"), "passed": multi_status == 422 and multi.get("code") == "MULTIPLE_FACES"},
    }
    return {"mode": "real-model-http-self-retrieval", "gallerySize": len(gallery.index.people), "embeddingSize": EMBEDDING_SIZE,
            "samples": len(cases), "passed": frontend_ok and preview_ok and all(c["passed"] for c in cases) and all(c["passed"] for c in negative.values()),
            "frontendHttpStatus": frontend_status, "portraitPreviewPassed": preview_ok,
            "selfRecallAt5": sum(c["selfInTop5"] for c in cases) / len(cases),
            "medianLatencyMs": round(float(np.median([c["latencyMs"] for c in cases])), 1),
            "negativeCases": negative, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("benchmark/http-smoke.json"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = verify(args.corpus, args.cache, args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
