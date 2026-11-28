"""Exact nearest-neighbor search over a small gallery of portrait embeddings."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "people.json"
TOP_K = 5
PERSON_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    occupation: tuple[str, ...]
    visual_description: str
    source_title: str
    source_url: str
    portrait_url: str
    checked_at: str


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[Person]:
    records = json.loads(path.read_text(encoding="utf-8"))
    people = []
    for row in records:
        if not PERSON_ID.fullmatch(row["id"]):
            raise ValueError(f'Invalid person ID: {row["id"]!r}')
        for url in (row["sourceUrl"], row["portraitUrl"]):
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname:
                raise ValueError(f'{row["id"]}: source and portrait URLs must use HTTPS')
        people.append(Person(
            row["id"], row["name"], tuple(row["occupation"]), row["visualDescription"],
            row["sourceTitle"], row["sourceUrl"], row["portraitUrl"], row["checkedAt"],
        ))
    if not people or len({person.id for person in people}) != len(people):
        raise ValueError("The corpus must be non-empty and have unique IDs")
    return people


@dataclass(frozen=True)
class Hit:
    person: Person
    score: float

    def as_card(self) -> dict:
        person = self.person
        return {
            "personId": person.id,
            "name": person.name,
            "occupation": ", ".join(person.occupation),
            "portraitUrl": f"/portraits/{person.id}.jpg",
            "score": round(self.score, 6),
            "explanation": person.visual_description,
            "sources": [
                {"title": person.source_title, "url": person.source_url, "checkedAt": person.checked_at}
            ],
        }


class VectorIndex:
    def __init__(self, people: list[Person], vectors: np.ndarray):
        matrix = np.asarray(vectors, dtype=np.float32)
        if not people or matrix.ndim != 2 or matrix.shape[0] != len(people) or not matrix.shape[1]:
            raise ValueError("Expected one non-empty vector per portrait")
        ids = {person.id for person in people}
        if len(ids) != len(people):
            raise ValueError("Duplicate portrait IDs")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 0):
            raise ValueError("Portrait vectors must have finite, nonzero norms")
        self.people = tuple(people)
        self.vectors = matrix / norms

    def search(self, vector: np.ndarray, k: int = TOP_K) -> list[Hit]:
        if k <= 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self.vectors.shape[1],):
            raise ValueError("Query vector dimension does not match the index")
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Query vector must have a finite, nonzero norm")
        scores = np.clip(self.vectors @ (query / norm), -1, 1)
        order = sorted(range(len(self.people)), key=lambda row: (-scores[row], self.people[row].id))
        return [Hit(self.people[row], float(scores[row])) for row in order[:k]]
