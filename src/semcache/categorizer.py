"""Nearest-centroid query categoriser.

Each category's centroid is the normalised mean embedding of its training questions.
At query time the category is the centroid with the highest cosine similarity,
so no extra model is needed and the cost is one 3 x 384 matrix product.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class CentroidCategorizer:
    def __init__(self, categories: list[str] | None = None, centroids: np.ndarray | None = None):
        self.categories = list(categories or [])
        self.centroids = centroids

    def fit(self, emb: np.ndarray, cats: list[str] | np.ndarray) -> "CentroidCategorizer":
        cats = np.asarray(cats)
        self.categories = sorted(set(cats.tolist()))
        c = np.stack([emb[cats == k].mean(axis=0) for k in self.categories])
        self.centroids = (c / np.linalg.norm(c, axis=1, keepdims=True)).astype(np.float32)
        return self

    def predict(self, emb: np.ndarray) -> np.ndarray:
        emb = np.atleast_2d(emb)
        idx = (emb @ self.centroids.T).argmax(axis=1)
        return np.asarray(self.categories)[idx]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"categories": self.categories, "centroids": self.centroids.tolist()}))

    @classmethod
    def load(cls, path: str | Path) -> "CentroidCategorizer":
        d = json.loads(Path(path).read_text())
        return cls(d["categories"], np.asarray(d["centroids"], dtype=np.float32))
