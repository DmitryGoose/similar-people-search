"""Serve the existing LookAlike frontend and its portrait search endpoint."""

import argparse
import json
import re
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .assets import CACHE, Gallery, load_encoder, load_gallery
from .search import DEFAULT_CORPUS, ROOT
from .vision import FORMAT_BY_TYPE, MAX_IMAGE_BYTES, PhotoError, PortraitEncoder, decode_photo

MAX_BODY = MAX_IMAGE_BYTES + 64 * 1024
DIST = ROOT / "frontend" / "dist"
ASSET_PATH = re.compile(r"/assets/[a-zA-Z0-9][a-zA-Z0-9_.-]*")
PORTRAIT_PATH = re.compile(r"/portraits/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})\.jpg")
ASSET_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
PHOTO_STATUSES = {
    "INVALID_IMAGE": HTTPStatus.BAD_REQUEST,
    "IMAGE_TOO_LARGE": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "FACE_NOT_FOUND": HTTPStatus.UNPROCESSABLE_ENTITY,
    "MULTIPLE_FACES": HTTPStatus.UNPROCESSABLE_ENTITY,
}


def read_multipart_image(content_type: str, body: bytes) -> tuple[bytes, str]:
    invalid = PhotoError("INVALID_IMAGE", "Загрузите один файл JPG, PNG или WebP.")
    if "\r" in content_type or "\n" in content_type:
        raise invalid
    if not content_type.lower().startswith("multipart/form-data;"):
        raise invalid
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode("ascii", errors="replace") + body
    )
    if message.defects or not message.is_multipart():
        raise invalid
    parts = list(message.iter_parts())
    if len(parts) != 1:
        raise invalid
    part = parts[0]
    media_type = part.get_content_type()
    if (part.defects or part.is_multipart() or part.get_content_disposition() != "form-data"
            or part.get_param("name", header="content-disposition") != "image"
            or not part.get_filename() or media_type not in FORMAT_BY_TYPE):
        raise invalid
    image = part.get_payload(decode=True) or b""
    if len(image) > MAX_IMAGE_BYTES:
        raise PhotoError("IMAGE_TOO_LARGE", "Изображение больше 10 МБ.")
    return image, media_type


class LookAlikeServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], gallery: Gallery, encoder: PortraitEncoder):
        super().__init__(address, LookAlikeHandler)
        self.gallery = gallery
        self.encoder = encoder


class LookAlikeHandler(BaseHTTPRequestHandler):
    server: LookAlikeServer
    timeout = 15

    def send_content(self, status: HTTPStatus, content: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", (
                "default-src 'self'; img-src 'self' blob: https:; "
                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                "font-src 'self' https://fonts.gstatic.com; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            ))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status: HTTPStatus, payload: dict):
        self.send_content(
            status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            asset = DIST / "index.html"
            content_type = "text/html; charset=utf-8"
            if not asset.is_file():
                self.send_content(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    "Интерфейс LookAlike не собран. Из корня проекта выполните "
                    "npm --prefix frontend ci, затем npm --prefix frontend run build. "
                    "В PowerShell можно использовать npm.cmd вместо npm."
                    .encode("utf-8"),
                    "text/plain; charset=utf-8",
                )
                return
        elif ASSET_PATH.fullmatch(path):
            asset = DIST / path.lstrip("/")
            content_type = ASSET_TYPES.get(asset.suffix, "application/octet-stream")
        elif portrait := PORTRAIT_PATH.fullmatch(path):
            asset = self.server.gallery.previews.get(portrait.group(1))
            content_type = "image/jpeg"
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"message": "Страница не найдена."})
            return
        if asset is None or not asset.is_file():
            self.send_json(HTTPStatus.NOT_FOUND, {"message": "Файл не найден."})
            return
        self.send_content(HTTPStatus.OK, asset.read_bytes(), content_type)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/v1/search":
            self.send_json(HTTPStatus.NOT_FOUND, {"message": "Метод API не найден."})
            return
        request_id = uuid4().hex
        try:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > MAX_BODY:
                raise PhotoError("IMAGE_TOO_LARGE", "Изображение больше 10 МБ.")
            if length <= 0:
                raise PhotoError("INVALID_IMAGE", "Запрос не содержит изображения.")
            body = self.rfile.read(length)
            if len(body) != length:
                raise PhotoError("INVALID_IMAGE", "Не удалось полностью получить изображение.")
            image, media_type = read_multipart_image(self.headers.get("Content-Type", ""), body)
            photo = decode_photo(image, media_type)
            results = self.server.gallery.index.search(self.server.encoder.encode(photo))
        except PhotoError as error:
            self.send_json(PHOTO_STATUSES[error.code], {
                "requestId": request_id, "code": error.code, "message": str(error),
            })
            return
        except (RuntimeError, ValueError) as error:
            self.log_error("Image search %s failed (%s)", request_id, type(error).__name__)
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {
                "requestId": request_id, "code": "SEARCH_UNAVAILABLE",
                "message": "Не удалось вычислить сходство. Попробуйте загрузить фото ещё раз.",
            })
            return

        self.send_json(HTTPStatus.OK, {
            "requestId": request_id,
            "gallerySize": len(self.server.gallery.index.people),
            "results": [hit.as_card() for hit in results],
        })


def main():
    parser = argparse.ArgumentParser(description="Run the local LookAlike photo search")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        gallery = load_gallery(args.corpus, args.cache)
        encoder = load_encoder(args.cache)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    with LookAlikeServer(("127.0.0.1", args.port), gallery, encoder) as server:
        print(f"LookAlike: http://127.0.0.1:{server.server_port}/", flush=True)
        print(f"Портретов в индексе: {len(gallery.index.people)}. Поиск работает на CPU.", flush=True)
        if not (DIST / "index.html").is_file():
            print("Frontend build missing. Run npm ci and npm run build in frontend,")
            print("or run npm run dev in frontend to use the Vite development server.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
