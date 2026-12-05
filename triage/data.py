"""Load the pinned Kaggle CSV, add surrogate ids and draw the reproducible data splits."""

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from triage.config import Config
from triage.labels import PRIORITY_TO_URGENCY, QUEUE_TO_TOPIC, Topic, Urgency
from triage.preprocessing import build_text, short_hash, snippet, word_count

log = logging.getLogger(__name__)

SPLITS = ("deliverable", "eval", "calibration", "pool")
_COLUMNS = ["subject", "body", "queue", "priority", "language"]


@dataclass(frozen=True)
class Ticket:
    """One customer ticket in the shape the agent consumes. The label columns ride along
    for the evaluation only; no agent step reads them."""

    ticket_id: str
    text: str
    snippet: str
    body_hash: str
    word_count: int
    language_dataset: str | None = None  # metadata language of the channel; None for live tickets
    queue: str | None = None  # weak topic label, evaluation only
    priority: str | None = None  # weak urgency label, evaluation only


@dataclass(frozen=True)
class PoolTicket:
    """A labelled neighbour for the kNN second opinion."""

    text: str
    topic: Topic  # weak label: mapped queue
    urgency: Urgency  # dataset priority


def load_frame(cfg: Config) -> pd.DataFrame:
    """Read the dataset and keep what this project needs.

    `row` is the 0-based position in the pinned file and serves as the surrogate ticket
    id, because the dataset has no id column.
    """
    frame = pd.read_csv(cfg.dataset_path, usecols=_COLUMNS, dtype=str, keep_default_na=False)
    frame["row"] = range(len(frame))
    frame["text"] = [build_text(s, b) for s, b in zip(frame["subject"], frame["body"])]
    n_raw = len(frame)
    frame = frame[(frame["text"] != "") & frame["language"].isin(cfg.languages)]
    log.info("Loaded %d of %d rows (dropped: empty text or unsupported language)", len(frame), n_raw)
    return frame.reset_index(drop=True)


def make_splits(frame: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Draw the four disjoint splits described in docs/ANALYSIS.md, Section 4.

    eval (2,000) and calibration (1,000) are stratified by language x queue, the pool
    (2,000) by priority, and the deliverable (250) is a stratified subsample of eval, so
    the pilot and the deliverable are part of the evaluation.
    """
    stratum = frame["language"] + "|" + frame["queue"]
    eval_df, rest = train_test_split(frame, train_size=cfg.eval_n, stratify=stratum, random_state=cfg.seed)
    pool_df, rest = train_test_split(rest, train_size=cfg.pool_n, stratify=rest["priority"], random_state=cfg.seed)
    cal_df, _ = train_test_split(
        rest, train_size=cfg.calibration_n, stratify=stratum.loc[rest.index], random_state=cfg.seed
    )
    deliv_df, _ = train_test_split(
        eval_df, train_size=cfg.deliverable_n, stratify=stratum.loc[eval_df.index], random_state=cfg.seed
    )
    splits = {"deliverable": deliv_df, "eval": eval_df, "calibration": cal_df, "pool": pool_df}
    _validate(splits, cfg)
    return {name: df.sort_values("row").reset_index(drop=True) for name, df in splits.items()}


def _validate(splits: dict[str, pd.DataFrame], cfg: Config) -> None:
    expected = {
        "deliverable": cfg.deliverable_n,
        "eval": cfg.eval_n,
        "calibration": cfg.calibration_n,
        "pool": cfg.pool_n,
    }
    for name, df in splits.items():
        if len(df) != expected[name]:
            raise RuntimeError(f"split {name!r} has {len(df)} rows, expected {expected[name]}")
    rows = {name: set(df["row"]) for name, df in splits.items()}
    if not rows["deliverable"] <= rows["eval"]:
        raise RuntimeError("the deliverable split must be part of the eval split")
    if rows["eval"] & rows["pool"] or rows["eval"] & rows["calibration"] or rows["pool"] & rows["calibration"]:
        raise RuntimeError("eval, calibration and pool splits must not overlap")


def frame_to_tickets(frame: pd.DataFrame, cfg: Config) -> list[Ticket]:
    return [
        Ticket(
            ticket_id=f"R{int(row):05d}",
            text=text,
            snippet=snippet(text, cfg.snippet_chars),
            body_hash=short_hash(text),
            word_count=word_count(text),
            language_dataset=lang,
            queue=queue,
            priority=priority,
        )
        for row, text, lang, queue, priority in zip(
            frame["row"], frame["text"], frame["language"], frame["queue"], frame["priority"]
        )
    ]


def frame_to_pool(frame: pd.DataFrame) -> list[PoolTicket]:
    """Label pool tickets with the weak-label mapping (queue -> topic, priority -> urgency)."""
    return [
        PoolTicket(text=text, topic=QUEUE_TO_TOPIC[queue], urgency=PRIORITY_TO_URGENCY[priority])
        for text, queue, priority in zip(frame["text"], frame["queue"], frame["priority"])
    ]


def load_split(cfg: Config, split: str, n: int | None = None, lang: str = "both") -> list[Ticket] | list[PoolTicket]:
    """Tickets of one split, optionally limited to the first n and to one language."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {SPLITS}")
    if lang != "both" and lang not in cfg.languages:
        raise ValueError(f"unsupported language {lang!r}; choose one of {cfg.languages} or 'both'")
    rows = make_splits(load_frame(cfg), cfg)[split]
    if lang != "both":
        rows = rows[rows["language"] == lang]
    if n is not None:
        rows = rows.head(n)
    if split == "pool":
        return frame_to_pool(rows)
    return frame_to_tickets(rows, cfg)
