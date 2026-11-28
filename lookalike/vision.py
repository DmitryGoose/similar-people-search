"""Detect one face, crop the portrait and encode it with DINOv2 on CPU."""

import os
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
FORMAT_BY_TYPE = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
DETECTOR_SIZE = 640
EMBEDDING_SIZE = 384
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
PIXEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PhotoError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def decode_photo(data: bytes, media_type: str | None = None) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise PhotoError("IMAGE_TOO_LARGE", "Изображение больше 10 МБ.")
    try:
        with Image.open(BytesIO(data)) as photo:
            if photo.width * photo.height > MAX_IMAGE_PIXELS:
                raise PhotoError("IMAGE_TOO_LARGE", "Уменьшите изображение до 25 мегапикселей.")
            if (photo.format not in FORMAT_BY_TYPE.values()
                    or (media_type is not None and photo.format != FORMAT_BY_TYPE.get(media_type))
                    or getattr(photo, "is_animated", False)):
                raise PhotoError("INVALID_IMAGE", "Загрузите обычное изображение JPG, PNG или WebP.")
            return ImageOps.exif_transpose(photo).convert("RGB")
    except Image.DecompressionBombError as error:
        raise PhotoError("IMAGE_TOO_LARGE", "Уменьшите изображение до 25 мегапикселей.") from error
    except (OSError, ValueError) as error:
        raise PhotoError("INVALID_IMAGE", "Не удалось открыть изображение.") from error


def face_crop(photo: Image.Image, box: np.ndarray) -> Image.Image:
    x, y, width, height = (float(value) for value in box[:4])
    # Include the hairstyle and jaw while reducing the amount of background.
    side = max(1, min(photo.width, photo.height, round(1.6 * max(width, height))))
    left = max(0, min(photo.width - side, round(x + width / 2 - side / 2)))
    top = max(0, min(photo.height - side, round(y + height * 0.42 - side / 2)))
    return photo.crop((left, top, left + side, top + side))


def model_input(crop: Image.Image) -> np.ndarray:
    # Use grayscale for both the color queries and the mostly monochrome gallery.
    image = ImageOps.grayscale(crop).convert("RGB")
    image = image.resize((256, 256), Image.Resampling.BICUBIC).crop((16, 16, 240, 240))
    pixels = np.asarray(image, dtype=np.float32) / 255
    normalized = (pixels - PIXEL_MEAN) / PIXEL_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])


class PortraitEncoder:
    def __init__(self, detector_path: Path, encoder_path: Path):
        import cv2
        import onnxruntime as ort

        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (DETECTOR_SIZE, DETECTOR_SIZE), 0.82)
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.model = ort.InferenceSession(str(encoder_path), settings, providers=["CPUExecutionProvider"])
        self.input_name = self.model.get_inputs()[0].name
        self.lock = Lock()

    def _detect_face(self, photo: Image.Image) -> np.ndarray:
        scale = min(2.0, DETECTOR_SIZE / max(photo.size))
        size = (max(1, round(photo.width * scale)), max(1, round(photo.height * scale)))
        if min(size) < 32:
            raise PhotoError("FACE_NOT_FOUND", "Изображение слишком маленькое или узкое для поиска лица.")
        scaled = photo.resize(size, Image.Resampling.BILINEAR)
        pixels = self.cv2.cvtColor(np.asarray(scaled), self.cv2.COLOR_RGB2BGR)
        self.detector.setInputSize(size)
        _, faces = self.detector.detect(pixels)
        if faces is None or len(faces) == 0:
            raise PhotoError("FACE_NOT_FOUND", "Лицо не обнаружено. Попробуйте чёткий портрет анфас.")
        if len(faces) != 1:
            raise PhotoError("MULTIPLE_FACES", "На фото несколько лиц. Загрузите портрет одного человека.")
        return faces[0, :4] / np.array([size[0] / photo.width, size[1] / photo.height] * 2)

    def encode(self, photo: Image.Image) -> np.ndarray:
        with self.lock:
            try:
                box = self._detect_face(photo)
                pixels = model_input(face_crop(photo, box))
                tokens, = self.model.run(["last_hidden_state"], {self.input_name: pixels})
            except PhotoError:
                raise
            except Exception as error:
                raise RuntimeError("Could not run the portrait models") from error
        vector = np.asarray(tokens[0, 0], dtype=np.float32)
        if vector.shape != (EMBEDDING_SIZE,) or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError("DINOv2 returned an invalid portrait embedding")
        return vector
