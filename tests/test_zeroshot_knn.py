"""Unit tests of the zero-shot scorer (pooling and margin) and the kNN index."""

import numpy as np
import pytest

from triage.tools.knn import KnnIndex
from triage.tools.zeroshot import ZeroShotScorer


class OneHot:
    dim = 4

    def encode(self, texts):
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            vectors[index, {"a": 0, "b": 1, "c": 2, "neutral": 3}[text]] = 1.0
        return vectors


def test_top2_pooling_averages_the_two_best_descriptions():
    scorer = ZeroShotScorer(OneHot(), {"x": ["a", "b", "neutral"], "y": ["c", "neutral", "neutral"]}, "top2")
    halfway = np.array([1, 1, 0, 0], dtype=np.float32) / np.sqrt(2)
    scores = scorer.scores(halfway)
    assert scores["x"] == pytest.approx(1 / np.sqrt(2))  # a and b are equally the two best
    assert scores["y"] == 0.0
    best, margin, runner_up, _ = scorer.rank(halfway)
    assert (best, runner_up) == ("x", "y") and margin == pytest.approx(1 / np.sqrt(2))


def test_max_pooling_takes_the_single_best_description():
    scorer = ZeroShotScorer(OneHot(), {"x": ["a", "neutral"], "y": ["b"]}, "max")
    assert scorer.scores(np.array([1, 0, 0, 0], dtype=np.float32)) == {"x": 1.0, "y": 0.0}


def test_single_description_classes_are_supported():
    scorer = ZeroShotScorer(OneHot(), {"x": ["a"], "y": ["b"]}, "top2")
    assert scorer.scores(np.array([1, 0, 0, 0], dtype=np.float32)) == {"x": 1.0, "y": 0.0}


def test_unknown_pooling_rule_is_rejected():
    try:
        ZeroShotScorer(OneHot(), {"x": ["a"]}, "median")
    except ValueError as error:
        assert "pooling" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_knn_vote_counts_neighbours_and_agreement():
    index = KnnIndex(OneHot().encode(["a", "a", "b", "c", "neutral"]), ["x", "x", "y", "z", "n"], k=5)
    label, agreed, counts = index.vote(np.array([1, 0, 0, 0], dtype=np.float32))
    assert (label, agreed, counts) == ("x", 2, {"x": 2, "y": 1, "z": 1, "n": 1})
    assert index.neighbours(np.array([1, 0, 0, 0], dtype=np.float32))[0][1] == 1.0
