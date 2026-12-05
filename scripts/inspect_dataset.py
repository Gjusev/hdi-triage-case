"""Print the dataset profile quoted in docs/ANALYSIS.md, Section 3.

    .venv\\Scripts\\python.exe scripts\\inspect_dataset.py
"""

import os
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage.config import Config  # noqa: E402
from triage.data import load_frame  # noqa: E402
from triage.labels import QUEUE_TO_TOPIC, UNAMBIGUOUS_QUEUES  # noqa: E402
from triage.preprocessing import word_count  # noqa: E402

CLAIM_WORDS = re.compile(
    r"(?i)\b(?:damage[ds]?|defect(?:ive|s)?|warranty|refund(?:ed|ing)?|compensat(?:e|ion|ed)|reimburs(?:e|ement)|"
    r"data loss|lost data|insurance|insured)\b"
)


def pct(part: float, whole: float) -> str:
    return f"{part / whole:.1%}"


def main() -> None:
    if len(sys.argv) > 1:
        os.environ["TRIAGE_DATA_PATH"] = sys.argv[1]
    cfg = Config()
    raw = pd.read_csv(cfg.dataset_path, dtype=str, keep_default_na=False)
    frame = load_frame(cfg)
    n = len(frame)
    print(f"file: {cfg.dataset_path}")
    print(f"shape: {raw.shape[0]} rows x {raw.shape[1]} columns")
    print(f"columns: {list(raw.columns)}")

    languages = raw["language"].value_counts()
    print("\nlanguages:", {k: f"{v} ({pct(v, n)})" for k, v in languages.items()})
    german_share = raw.assign(de=raw["language"] == "de").groupby("queue")["de"].mean()
    print(f"german share per queue: {german_share.min():.1%} - {german_share.max():.1%}")

    print("\nqueues:")
    for queue, count in raw["queue"].value_counts().items():
        flag = "unambiguous" if queue in UNAMBIGUOUS_QUEUES else "interpretive"
        print(f"  {queue:34s} {count:5d} {pct(count, n):>6}  -> {QUEUE_TO_TOPIC[queue].value:24s} ({flag})")
    weak = Counter(QUEUE_TO_TOPIC[q].value for q in raw["queue"])
    print("weak topic distribution:", {k: f"{pct(v, n)}" for k, v in weak.most_common()})

    print("\npriority:", {k: f"{v} ({pct(v, n)})" for k, v in raw["priority"].value_counts().items()})
    print("type:", {k: f"{v} ({pct(v, n)})" for k, v in raw["type"].value_counts().items()})

    empty_subject = int((raw["subject"].str.strip() == "").sum())
    print(f"\nempty subject: {empty_subject} ({pct(empty_subject, n)})")
    words = raw["body"].fillna("").map(word_count)
    print(f"body words: median {int(words.median())}, 1st percentile {int(words.quantile(0.01))}, max {int(words.max())}")
    print(f"tickets under 10 words: {int((words < 10).sum())} ({pct((words < 10).sum(), n)}); under 20 words: {int((words < 20).sum())}")
    print(f"duplicate bodies: {int(raw['body'].duplicated().sum())}")

    body = raw["body"].fillna("")
    patterns = {
        "e-mail addresses": r"[\w.+-]+@[\w-]+\.[\w.]+",
        "phone-like numbers": r"\+?\d[\d\s()/\-]{7,}\d",
        "policy/contract/order numbers": r"(?i)\b(?:policy|contract|order|vertrag)\w*\s*(?:no|number|nr|nummer|#)?\s*[:#]?\s*[A-Z]{0,3}\d{4,}",
    }
    print("\npersonal data / reference numbers (rows with a match):")
    for name, pattern in patterns.items():
        print(f"  {name}: {int(body.str.contains(pattern, regex=True).sum())}")
    english = raw["language"] == "en"
    print(f"claim-like wording in English tickets: {int(body[english].str.contains(CLAIM_WORDS).sum())} of {int(english.sum())}")


if __name__ == "__main__":
    main()
