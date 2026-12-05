"""Unit tests of the reproducible data splits (skipped when the dataset is not present)."""

import pytest

from triage.config import Config
from triage.data import load_frame, make_splits


@pytest.fixture(scope="module")
def cfg():
    try:
        load_frame(Config())
    except Exception as error:  # dataset not downloaded
        pytest.skip(f"dataset not available: {error}")
    return Config()


def test_split_sizes_and_disjointness(cfg):
    frame = load_frame(cfg)
    splits = make_splits(frame, cfg)
    assert {name: len(part) for name, part in splits.items()} == {
        "deliverable": 250,
        "eval": 2000,
        "calibration": 1000,
        "pool": 2000,
    }
    rows = {name: set(part["row"]) for name, part in splits.items()}
    assert not rows["eval"] & rows["pool"]
    assert not rows["eval"] & rows["calibration"]
    assert not rows["pool"] & rows["calibration"]
    assert rows["deliverable"] <= rows["eval"]


def test_splits_are_deterministic(cfg):
    frame = load_frame(cfg)
    first = make_splits(frame, cfg)
    second = make_splits(frame, cfg)
    for name in first:
        assert list(first[name]["row"]) == list(second[name]["row"])
