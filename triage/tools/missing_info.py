"""The missing-info checker: a clarity gate (blocking) and reference slots (non-blocking).

Clarity is decided by the embedding model (similarity to "specific" vs. "vague" texts)
plus a word-count heuristic. The reference slots (policy number, date, error message)
are found with regular expressions: a rule-based complement for details that are either
in the text or are not.
"""

import numpy as np

from triage import wording
from triage.config import Config
from triage.labels import Topic
from triage.preprocessing import word_count
from triage.schemas import ClarityResult, MissingInfoResult
from triage.tools.zeroshot import ZeroShotScorer

# Asked (in this order) when triage is blocked and no topic can be trusted yet.
_BLOCKED_SLOTS = ("detail", "reference")


class MissingInfoChecker:
    def __init__(self, cfg: Config, embedder, clarity_texts=None, questions=None):
        texts = wording.flatten(clarity_texts or wording.CLARITY_TEXTS, cfg.languages)
        self._scorer = ZeroShotScorer(embedder, texts, cfg.pooling)
        self._questions = questions or wording.QUESTIONS

    def clarity_gate(self, text: str, vector: np.ndarray, cfg: Config, topic_margin: float | None = None) -> ClarityResult:
        """Block the ticket when it contains no identifiable problem or request.

        Two signals: a word-count heuristic for messages too short to say anything, and
        the similarity of the text to a "specific report" versus a "vague cry for help".
        The second signal only blocks when no topic is recognisable either
        (`topic_margin` below the threshold): a short question with a clear topic is
        specific enough to triage, even though it does not read like a problem report.
        """
        scores = self._scorer.scores(vector)
        specific, vague = scores["specific"], scores["vague"]
        words = word_count(text)
        reasons = []
        if words < cfg.min_words:
            reasons.append("too_short")
        reads_vague = vague - specific > cfg.clarity_margin
        no_topic = topic_margin is None or topic_margin < cfg.topic_margin
        if reads_vague and no_topic:
            reasons.append("vague")
        return ClarityResult(
            needs_more_info=bool(reasons),
            reasons=reasons,
            word_count=words,
            specific=round(specific, 4),
            vague=round(vague, 4),
        )

    def reference_questions(
        self, text: str, topic: Topic, language: str, blocked: bool, max_questions: int, uncertain: bool = False
    ) -> MissingInfoResult:
        """Questions for the customer: what is missing, phrased in the ticket's language."""
        if blocked:
            missing: list[str] = []
            slots = list(_BLOCKED_SLOTS)
        else:
            missing = [slot for slot in wording.TOPIC_SLOTS[topic] if not wording.SLOT_PATTERNS[slot].search(text)]
            slots = missing
        templates = self._questions.get(language, self._questions["en"])  # English if unsupported
        questions = list(dict.fromkeys(templates[slot] for slot in slots if slot in templates))
        if uncertain:  # the topic itself is unclear: ask what the request is about
            questions.insert(0, templates["topic"])
        return MissingInfoResult(missing_slots=missing, clarification_questions=questions[:max_questions])


def safety_check(text: str) -> list[str]:
    """Safety net: the keyword categories whose pattern matches the text."""
    return [name for name, pattern in wording.SAFETY_PATTERNS.items() if pattern.search(text)]
