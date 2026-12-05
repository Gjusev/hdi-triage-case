"""Urgency scoring: zero-shot similarity to urgency descriptions, fused with a kNN vote.

The fusion is confidence-gated and biased upwards: missing an urgent ticket costs more
than a false alarm, so any disagreement resolves to the higher level.
"""

import numpy as np

from triage import wording
from triage.config import Config
from triage.labels import URGENCY_RANK, Urgency
from triage.schemas import UrgencyResult
from triage.tools.knn import KnnIndex
from triage.tools.zeroshot import ZeroShotScorer


class UrgencyScorer:
    def __init__(self, cfg: Config, embedder, knn: KnnIndex | None = None, urgency_texts=None):
        texts = wording.flatten(urgency_texts or wording.URGENCY_TEXTS, cfg.languages)
        self._scorer = ZeroShotScorer(embedder, texts, cfg.pooling)
        self._knn = knn  # index over the labelled pool, labels are urgency names

    def assess(self, vector: np.ndarray, cfg: Config) -> UrgencyResult:
        label, margin, _, _ = self._scorer.rank(vector)
        zero_shot = Urgency(label)
        knn_level, knn_votes, agreed = None, {}, 0
        if self._knn is not None:
            knn_label, agreed, knn_votes = self._knn.vote(vector)
            knn_level = Urgency(knn_label)
        urgency, rule = self.fuse(zero_shot, margin, knn_level, agreed, cfg)
        return UrgencyResult(
            urgency=urgency,
            zero_shot_urgency=zero_shot,
            zero_shot_margin=round(margin, 4),
            knn_urgency=knn_level,
            knn_agreed=agreed,
            knn_votes=knn_votes,
            fusion_rule=rule,
        )

    @staticmethod
    def fuse(
        zero_shot: Urgency, margin: float, knn_level: Urgency | None, agreed: int, cfg: Config
    ) -> tuple[Urgency, str]:
        """Return the fused urgency and the name of the rule that produced it."""
        if knn_level is None:
            return zero_shot, "zero_shot_only"
        zero_shot_confident = margin >= cfg.urgency_margin
        knn_confident = agreed >= cfg.knn_agree
        if zero_shot == knn_level:
            return zero_shot, "both_agree" if zero_shot_confident and knn_confident else "agree_low_confidence"
        if zero_shot_confident and not knn_confident:
            return zero_shot, "zero_shot_confident_knn_split"
        if knn_confident and not zero_shot_confident:
            return knn_level, "knn_confident_zero_shot_unsure"
        # Both confident but they disagree, or neither is confident: the higher level wins,
        # because a missed urgent ticket costs far more than a wrongly prioritised one.
        higher = zero_shot if URGENCY_RANK[zero_shot] > URGENCY_RANK[knn_level] else knn_level
        rule = "disagreement_higher_wins" if zero_shot_confident and knn_confident else "both_unsure_higher_wins"
        return higher, rule
