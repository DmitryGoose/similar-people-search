"""Content hashes for duplicate screening, independent of URL and encoding."""

import hashlib

import numpy as np
from PIL import Image, ImageOps


def portrait_hashes(photo):
    import cv2

    pixels = np.asarray(photo.convert("RGB"))
    exact = hashlib.sha256(str(photo.size).encode() + pixels.tobytes()).hexdigest()
    small = np.asarray(ImageOps.grayscale(photo).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    values = cv2.dct(small)[:8, :8].reshape(-1)[1:]
    bits = values > np.median(values)
    perceptual = int("".join("1" if b else "0" for b in bits), 2)
    return exact, perceptual


class DuplicateScreen:
    def __init__(self, distance=4):
        self.distance = distance
        self.exact = {}
        self.perceptual = []

    def find(self, exact, perceptual):
        if exact in self.exact:
            return self.exact[exact]
        return next((doc_id for other, doc_id in self.perceptual
                     if (other ^ perceptual).bit_count() <= self.distance), None)

    def add(self, doc_id, exact, perceptual):
        self.exact[exact] = doc_id
        self.perceptual.append((perceptual, doc_id))
