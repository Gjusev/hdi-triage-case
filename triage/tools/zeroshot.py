"""Zero-shot classification by similarity to short class descriptions."""

import numpy as np

POOLING_RULES = ("top2", "max", "mean")


class ZeroShotScorer:
    """Scores a text vector against class descriptions.

    Each class is described by several short texts, in every supported language. How the
    similarities within one class are combined is the "pooling" rule:

      "top2"  mean of its two best descriptions (default: best agreement with the weak
              labels on the calibration split, and it stops a class from winning merely
              because it has more descriptions)
      "max"   its single best description
      "mean"  the mean over all of its descriptions
    """

    def __init__(self, embedder, class_texts: dict[str, list[str]], pooling: str = "top2"):
        if pooling not in POOLING_RULES:
            raise ValueError(f"unknown pooling {pooling!r}; choose one of {POOLING_RULES}")
        self.pooling = pooling
        self.labels = list(class_texts)
        self._blocks = [
            np.asarray(embedder.encode(texts), dtype=np.float32) for texts in class_texts.values()
        ]

    def _pool(self, similarities: np.ndarray) -> float:
        if self.pooling == "max" or len(similarities) == 1:
            return float(similarities.max())
        if self.pooling == "mean":
            return float(similarities.mean())
        return float(np.sort(similarities)[-2:].mean())

    def scores(self, vector: np.ndarray) -> dict[str, float]:
        """Similarity of the text to every class (all vectors have unit length)."""
        v = np.asarray(vector, dtype=np.float32)
        return {label: self._pool(block @ v) for label, block in zip(self.labels, self._blocks)}

    def rank(self, vector: np.ndarray) -> tuple[str, float, str, dict[str, float]]:
        """Return (best label, margin to the second-best, runner-up label, all scores)."""
        scores = self.scores(vector)
        ordered = sorted(scores, key=scores.get, reverse=True)
        return ordered[0], float(scores[ordered[0]] - scores[ordered[1]]), ordered[1], scores
