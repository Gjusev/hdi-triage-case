"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage import wording  # noqa: E402
from tests import fakes  # noqa: E402


@pytest.fixture
def fake_wording(monkeypatch):
    """Replace the production class texts with one-marker texts for the FakeEmbedder."""
    monkeypatch.setattr(wording, "TOPIC_TEXTS", fakes.TOPIC_TEXTS)
    monkeypatch.setattr(wording, "URGENCY_TEXTS", fakes.URGENCY_TEXTS)
    monkeypatch.setattr(wording, "CLARITY_TEXTS", fakes.CLARITY_TEXTS)
