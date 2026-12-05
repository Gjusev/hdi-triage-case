"""Topic classification: zero-shot similarity to insurance-worded class texts.

The kNN second opinion is a conditional follow-up: it only runs when the zero-shot margin
is low and the orchestrator allows it, and it records what it contributed.
"""

import numpy as np

from triage import wording
from triage.config import Config
from triage.labels import Topic
from triage.schemas import TopicResult
from triage.tools.knn import KnnIndex
from triage.tools.zeroshot import ZeroShotScorer


class TopicClassifier:
    def __init__(self, cfg: Config, embedder, knn: KnnIndex | None = None, topic_texts=None):
        texts = wording.flatten(topic_texts or wording.TOPIC_TEXTS, cfg.languages)
        self._scorer = ZeroShotScorer(embedder, texts, cfg.pooling)
        self._knn = knn  # index over the labelled pool, labels are topic names

    def classify(self, vector: np.ndarray, cfg: Config, allow_second_opinion: bool = True) -> TopicResult:
        """Zero-shot topic first; on a low margin, ask the labelled neighbours."""
        label, margin, runner_up, scores = self._scorer.rank(vector)
        result = TopicResult(
            topic=Topic(label),
            zero_shot_topic=Topic(label),
            margin=round(margin, 4),
            runner_up=Topic(runner_up),
            scores={name: round(score, 4) for name, score in scores.items()},
        )
        if margin >= cfg.topic_margin or not allow_second_opinion:
            return result  # clear enough, or the orchestrator decided not to use it
        if self._knn is None:
            result.uncertain = True  # no labelled pool: a low margin stays uncertain
            return result

        knn_label, agreed, votes = self._knn.vote(vector)
        result.second_opinion_ran = True
        result.knn_topic = Topic(knn_label)
        result.knn_agreed = agreed
        result.knn_votes = votes
        if agreed >= cfg.knn_agree:
            result.topic = Topic(knn_label)
            result.second_opinion_adopted = True
        else:
            result.uncertain = True  # the neighbours disagree as well
        return result
