"""Cosine k-nearest-neighbour lookup over a pool of labelled vectors."""

from collections import Counter

import numpy as np


class KnnIndex:
    """Brute-force cosine kNN: exact, and fast enough for a few thousand neighbours."""

    def __init__(self, vectors: np.ndarray, labels: list[str], k: int):
        self._vectors = np.asarray(vectors, dtype=np.float32)
        self.labels = list(labels)
        self.k = int(k)

    def neighbours(self, vector: np.ndarray) -> list[tuple[str, float]]:
        """The k nearest labels with their cosine similarity, most similar first."""
        similarities = self._vectors @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-similarities)[: self.k]
        return [(self.labels[i], float(similarities[i])) for i in top]

    def vote(self, vector: np.ndarray) -> tuple[str | None, int, dict[str, int]]:
        """Majority label among the k neighbours: (label, how many agreed, vote counts)."""
        counts = Counter(label for label, _ in self.neighbours(vector))
        if not counts:
            return None, 0, {}
        label, agreed = counts.most_common(1)[0]
        return label, agreed, dict(counts)
