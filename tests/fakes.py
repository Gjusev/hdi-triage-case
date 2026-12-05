"""Test doubles: a deterministic fake embedder and short class texts that fit it."""

import re

import numpy as np

from triage.data import Ticket
from triage.labels import Topic, Urgency
from triage.preprocessing import word_count

# Each marker word maps to its own dimension of the fake vector space.
MARKERS = ["contract", "damage", "invoice", "login", "unrelated", "urgent", "soon", "question", "detailed", "vague"]


class FakeEmbedder:
    """Stands in for the embedding model.

    A text's vector is the sum of one-hot vectors for the marker words it contains,
    normalised to unit length. Texts without any marker share a neutral direction, so
    two marker-free texts are identical while differing from every class text.
    """

    dim = len(MARKERS) + 1

    def encode(self, texts):
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            words = set(re.findall(r"[a-z]+", text.lower()))
            for position, marker in enumerate(MARKERS):
                if marker in words:
                    vectors[index, position] = 1.0
            if not vectors[index].any():
                vectors[index, -1] = 1.0
        return vectors


TOPIC_TEXTS = {
    Topic.POLICY: {"en": ["contract"], "de": ["contract"]},
    Topic.CLAIMS: {"en": ["damage"], "de": ["damage"]},
    Topic.BILLING: {"en": ["invoice"], "de": ["invoice"]},
    Topic.TECHNICAL: {"en": ["login"], "de": ["login"]},
    Topic.OTHER: {"en": ["unrelated"], "de": ["unrelated"]},
}

URGENCY_TEXTS = {
    Urgency.HIGH: {"en": ["urgent"], "de": ["urgent"]},
    Urgency.MEDIUM: {"en": ["soon"], "de": ["soon"]},
    Urgency.LOW: {"en": ["question"], "de": ["question"]},
}

CLARITY_TEXTS = {"specific": {"en": ["detailed"], "de": ["detailed"]}, "vague": {"en": ["vague"], "de": ["vague"]}}


def make_ticket(text: str, language: str | None = None, ticket_id: str = "R00001") -> Ticket:
    return Ticket(
        ticket_id=ticket_id,
        text=text,
        snippet=text[:160],
        body_hash="00000000",
        word_count=word_count(text),
        language_dataset=language,
        queue="Customer Service",
        priority="medium",
    )
