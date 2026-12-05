"""Central configuration: model, data splits, thresholds, output settings.

Thresholds were fixed on the calibration split (1,000 tickets, disjoint from the
evaluation sample and from the labelled pool) before the evaluation sample was run; see
docs/ANALYSIS.md, Section 8, and scripts/calibrate.py. They are plain numbers so that
every decision of the agent can be traced back to one of them.
"""

import os
from dataclasses import asdict, dataclass, replace
from typing import Any

DATASET_FILE = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
DATASET_VERSION = 14
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Config:
    # --- model ---
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    device: str = "cpu"
    batch_size: int = 64
    max_seq_tokens: int = 512  # longer texts are cut by the tokenizer, never an error
    query_prefix: str = "query: "  # required by the E5 family, see model card
    # How the similarities of a class's descriptions are combined. "top2" (mean of the two
    # best) agreed best with the weak labels on the calibration split.
    pooling: str = "top2"

    # --- data ---
    data_dir: str = "data"
    dataset_file: str = DATASET_FILE
    languages: tuple[str, ...] = ("en", "de")
    seed: int = 42
    deliverable_n: int = 250
    eval_n: int = 2000
    pool_n: int = 2000
    calibration_n: int = 1000

    # --- agent thresholds (calibrated, docs/ANALYSIS.md Section 8) ---
    language_confidence: float = 0.5  # below this the detector is "unsure" and metadata is used
    min_words: int = 10  # shorter tickets carry no identifiable problem (1.0 % of the dataset)
    clarity_margin: float = 0.0  # "vague" similarity above "specific" similarity blocks
    topic_margin: float = 0.0075  # below this the labelled neighbours are asked
    knn_k: int = 5  # neighbours consulted
    knn_agree: int = 3  # a 3-of-5 plurality counts as a confident second opinion
    urgency_margin: float = 0.02  # below this the zero-shot urgency is "not confident"

    # --- output ---
    out_dir: str = "outputs"
    snippet_chars: int = 160
    max_questions: int = 3

    @property
    def dataset_path(self) -> str:
        override = os.environ.get("TRIAGE_DATA_PATH")
        if override:
            return override
        return os.path.join(self.data_dir, self.dataset_file)

    def with_overrides(self, **changes: Any) -> "Config":
        unknown = set(changes) - set(asdict(self))
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return replace(self, **changes)
