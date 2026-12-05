"""Weak-label evaluation of triage results against the dataset's queue and priority.

    python evaluate.py --results outputs/eval_e5small --label e5-small
    python evaluate.py --results outputs/eval_e5small --label e5-small \
                       --results outputs/eval_e5base --label e5-base --out outputs/eval_report.md

Each --results is a directory written by main.py (triage_results.json and run_meta.json).
The dataset labels are used here and only here: queue -> topic and priority -> urgency
are weak references under a documented, partly interpretive mapping (docs/ANALYSIS.md,
Section 5). Every number is an agreement with an assumption, not an accuracy against
ground truth, so the majority-class baseline is printed next to each result.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage.config import Config  # noqa: E402
from triage.data import load_frame  # noqa: E402
from triage.labels import (  # noqa: E402
    PRIORITY_TO_URGENCY,
    QUEUE_TO_TOPIC,
    UNAMBIGUOUS_QUEUES,
    Action,
    Topic,
    Urgency,
)

TOPICS = [topic.value for topic in (Topic.POLICY, Topic.CLAIMS, Topic.BILLING, Topic.TECHNICAL, Topic.OTHER)]
LEVELS = [level.value for level in (Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH)]
BUCKETS = (0.0, 0.005, 0.01, 0.02, 0.03, 1.0)
ESCALATE = Action.ESCALATE.value
FAQ = Action.FAQ.value
REQUEST_INFO = Action.REQUEST_INFO.value
Z = 1.96  # 95 % Wilson interval


# ----------------------------------------------------------------------------- helpers
def wilson(successes: int, n: int) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion (reliable for small n, unlike w ± 1.96 s)."""
    if n == 0:
        return float("nan"), float("nan")
    share = successes / n
    denominator = 1 + Z * Z / n
    centre = (share + Z * Z / (2 * n)) / denominator
    half = Z * math.sqrt(share * (1 - share) / n + Z * Z / (4 * n * n)) / denominator
    return centre - half, centre + half


def pct(value: float) -> str:
    return "-" if value != value else f"{value:.1%}"


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def score(truth, predicted, labels: list[str], mask=None) -> dict:
    """Agreement, 95 % interval, Cohen's kappa, macro F1 and per-class P/R/F1."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if mask is not None:
        truth, predicted = truth[mask], predicted[mask]
    n = len(truth)
    if n == 0:
        return {"n": 0, "agreement": float("nan"), "low": float("nan"), "high": float("nan"), "kappa": float("nan"), "macro_f1": float("nan")}
    correct = int((truth == predicted).sum())
    low, high = wilson(correct, n)
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=labels, zero_division=0)
    kappa = cohen_kappa_score(truth, predicted) if len(set(truth)) > 1 and len(set(predicted)) > 1 else float("nan")
    return {
        "n": n,
        "agreement": correct / n,
        "low": low,
        "high": high,
        "kappa": float(kappa),
        "macro_f1": float(f1.mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }


def majority(truth) -> np.ndarray:
    return np.full(len(truth), Counter(truth).most_common(1)[0][0])


def confusion(truth, predicted, labels: list[str]) -> str:
    rows = []
    for row in labels:
        counts = Counter(p for t, p in zip(truth, predicted) if t == row)
        total = sum(counts.values())
        rows.append([f"**{row}**", *[counts[col] for col in labels], total, pct(counts[row] / total) if total else "-"])
    precisions = []
    for col in labels:
        predicted_n = sum(1 for p in predicted if p == col)
        precisions.append(pct(sum(1 for t, p in zip(truth, predicted) if p == col and t == col) / predicted_n) if predicted_n else "-")
    rows.append(["*precision*", *precisions, "", ""])
    return md_table(["weak label \\ predicted", *labels, "n", "recall"], rows)


def per_class(metrics: dict, labels: list[str]) -> str:
    return md_table(
        ["class", "precision", "recall", "F1", "weak support"],
        [
            [label, pct(p), pct(r), f"{f:.2f}", int(s)]
            for label, p, r, f, s in zip(labels, metrics["precision"], metrics["recall"], metrics["f1"], metrics["support"])
        ],
    )


def distribution(values) -> str:
    counts = Counter(values)
    total = sum(counts.values())
    return ", ".join(f"{key} {count / total:.1%}" for key, count in counts.most_common())


# ----------------------------------------------------------------------------- loading
def load_run(directory: Path) -> tuple[list[dict], dict]:
    payload = json.loads((directory / "triage_results.json").read_text(encoding="utf-8"))
    meta = json.loads((directory / "run_meta.json").read_text(encoding="utf-8"))
    return payload["results"], {**meta, "config": payload["config"]}


def joined_frame(results: list[dict], frame: pd.DataFrame) -> pd.DataFrame:
    by_row = frame.set_index("row")
    rows = []
    for result in results:
        source = by_row.loc[int(result["ticket_id"][1:])]
        rows.append(
            {
                "ticket_id": result["ticket_id"],
                "language": result["language"],
                "language_dataset": source["language"],
                "queue": source["queue"],
                "priority": source["priority"],
                "weak_topic": QUEUE_TO_TOPIC[source["queue"]].value,
                "weak_urgency": PRIORITY_TO_URGENCY[source["priority"]].value,
                "unambiguous": source["queue"] in UNAMBIGUOUS_QUEUES,
                "topic": result["topic"],
                "zero_shot_topic": result["zero_shot_topic"],
                "topic_confidence": result["topic_confidence"],
                "second_opinion_ran": result["second_opinion_ran"],
                "second_opinion_adopted": result["second_opinion_adopted"],
                "topic_uncertain": result["topic_uncertain"],
                "urgency": result["urgency"],
                "zero_shot_urgency": result["zero_shot_urgency"],
                "knn_urgency": result["knn_urgency"],
                "fusion_rule": result["fusion_rule"],
                "next_action": result["next_action"],
                "needs_more_info": result["needs_more_info"],
                "routing_rule": result["routing_rule"],
                "safety": bool(result["safety_categories"]),
                "questions": len(result["clarification_questions"]),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- one run
def run_section(label: str, df: pd.DataFrame, meta: dict) -> tuple[dict, list[str]]:
    total = len(df)
    unambiguous = df["unambiguous"].to_numpy()
    english = (df["language_dataset"] == "en").to_numpy()
    assessed = df["zero_shot_urgency"].notna().to_numpy()
    weak_high = (df["weak_urgency"] == "High").to_numpy()

    topic = score(df["weak_topic"], df["topic"], TOPICS)
    topic_zero = score(df["weak_topic"], df["zero_shot_topic"], TOPICS)
    topic_base = score(df["weak_topic"], majority(df["weak_topic"]), TOPICS)
    topic_unambiguous = score(df["weak_topic"], df["topic"], TOPICS, unambiguous)
    urgency = score(df["weak_urgency"], df["urgency"], LEVELS)
    urgency_zero = score(df["weak_urgency"][assessed], df["zero_shot_urgency"][assessed], LEVELS)
    urgency_knn = score(df["weak_urgency"][assessed], df["knn_urgency"][assessed], LEVELS)
    urgency_base = score(df["weak_urgency"], majority(df["weak_urgency"]), LEVELS)
    fused_high = df["urgency"].to_numpy()
    actions = Counter(df["next_action"])

    summary = {
        "label": label,
        "model": meta["config"].get("embedding_model"),
        "n": total,
        "topic": topic,
        "topic_unambiguous": topic_unambiguous,
        "urgency": urgency,
        "recall_high": float((fused_high[weak_high] == "High").mean()),
        "high_as_low": float((fused_high[weak_high] == "Low").mean()),
        "needs_info": int(df["needs_more_info"].sum()),
        "escalated": int(actions[ESCALATE]),
        "faq": int(actions[FAQ]),
        "ms": meta.get("timing_seconds", {}).get("per_ticket_ms"),
    }

    def row(name: str, m: dict, ci: bool = True) -> list:
        interval = f"{pct(m['low'])} – {pct(m['high'])}" if ci and m["n"] else "-"
        return [name, m["n"], pct(m["agreement"]), interval, f"{m['kappa']:.2f}" if m["kappa"] == m["kappa"] else "-", f"{m['macro_f1']:.2f}"]

    lines = [f"## Run `{label}`", ""]
    timing = meta.get("timing_seconds", {})
    lines += [
        f"Model `{summary['model']}`, {total} tickets ({int((df['language'] == 'de').sum())} written in German), "
        f"{timing.get('model_load', 0):.1f} s model load, {timing.get('pool_build', 0):.1f} s pool indexing, "
        f"{timing.get('per_ticket_ms', 0):.0f} ms per ticket.",
        "",
        "### Topic versus the mapped queue",
        "",
        md_table(
            ["classifier", "n", "agreement", "95 % interval", "kappa", "macro F1"],
            [
                row("final (zero-shot + second opinion)", topic),
                row("zero-shot only", topic_zero),
                row("unambiguous queues only", topic_unambiguous),
                row("English tickets", score(df["weak_topic"], df["topic"], TOPICS, english), False),
                row("German tickets", score(df["weak_topic"], df["topic"], TOPICS, ~english), False),
                row("**majority-class baseline**", topic_base),
                row("**majority baseline on unambiguous queues**", score(df["weak_topic"][unambiguous], majority(df["weak_topic"][unambiguous]), TOPICS)),
            ],
        ),
        "",
        "Per class, final topic:",
        "",
        per_class(topic, TOPICS),
        "",
        confusion(df["weak_topic"], df["topic"], TOPICS),
        "",
        f"Second opinion: consulted for {df['second_opinion_ran'].mean():.1%} of the tickets, "
        f"changed the topic in {df['second_opinion_adopted'].mean():.1%}, left {df['topic_uncertain'].mean():.1%} uncertain.",
        "",
        "### Urgency versus the dataset priority",
        "",
        md_table(
            ["signal", "n", "agreement", "95 % interval", "kappa", "macro F1", "weak High recalled", "weak High placed Low"],
            [
                [*row("fused (final)", urgency), pct(summary["recall_high"]), pct(summary["high_as_low"])],
                [*row("zero-shot only", urgency_zero), pct((df["zero_shot_urgency"][assessed][weak_high[assessed]] == "High").mean()), pct((df["zero_shot_urgency"][assessed][weak_high[assessed]] == "Low").mean())],
                [*row("kNN only", urgency_knn), pct((df["knn_urgency"][assessed][weak_high[assessed]] == "High").mean()), pct((df["knn_urgency"][assessed][weak_high[assessed]] == "Low").mean())],
                [*row("**majority-class baseline**", urgency_base), "-", "-"],
            ],
        ),
        "",
        confusion(df["weak_urgency"], df["urgency"], LEVELS),
        "",
        f"Urgency was not assessed for {int((~assessed).sum())} tickets blocked at the clarity gate; they carry Medium.",
        "",
        "### Is the topic margin informative?",
        "",
        md_table(
            ["margin", "tickets", "agreement (zero-shot)", "agreement (final)"],
            [
                [f"{low:.3f} – {high:.3f}", int(mask.sum()), pct(score(df["weak_topic"], df["zero_shot_topic"], TOPICS, mask)["agreement"]), pct(score(df["weak_topic"], df["topic"], TOPICS, mask)["agreement"])]
                for low, high in zip(BUCKETS, BUCKETS[1:])
                for mask in [((df["topic_confidence"] >= low) & (df["topic_confidence"] < high)).to_numpy()]
                if mask.sum()
            ],
        ),
        "",
        "### Selective routing: agreement if only confident tickets were automated",
        "",
        md_table(
            ["auto-route tickets with topic margin ≥", "coverage", "agreement among them (all / unambiguous queues)"],
            [
                [
                    f"{threshold:.3f}",
                    pct(confident.mean()),
                    f"{pct(score(df['weak_topic'][confident], df['topic'][confident], TOPICS)['agreement'])} / "
                    f"{pct(score(df['weak_topic'][confident & unambiguous], df['topic'][confident & unambiguous], TOPICS)['agreement'])}",
                ]
                for threshold in (0.0, 0.005, 0.01, 0.02, 0.03)
                for confident in [(df["topic_confidence"] >= threshold).to_numpy()]
            ],
        ),
        "",
        "### Behaviour of the agent",
        "",
        md_table(
            ["signal", "value"],
            [
                ["next action", distribution(df["next_action"])],
                ["escalated to a supervisor", f"{summary['escalated'] / total:.1%}"],
                ["FAQ / self-service", f"{summary['faq'] / total:.1%}"],
                ["needs more information", f"{summary['needs_info'] / total:.1%}"],
                ["routing rules", distribution(df["routing_rule"])],
                ["urgency fusion rules", distribution(df["fusion_rule"])],
                ["safety net matched", f"{df['safety'].mean():.1%}"],
                ["detected language differs from the dataset column", f"{(df['language'] != df['language_dataset']).mean():.1%}"],
                ["clarification questions per ticket", f"{df['questions'].mean():.2f}"],
            ],
        ),
        "",
    ]
    return summary, lines


def comparison(summaries: list[dict]) -> str:
    return md_table(
        ["run", "model", "tickets", "topic agreement", "topic, unambiguous queues", "topic macro F1", "urgency agreement", "weak High recalled", "weak High placed Low", "needs info", "escalated", "ms / ticket"],
        [
            [
                f"`{s['label']}`",
                f"`{s['model']}`",
                s["n"],
                f"{pct(s['topic']['agreement'])} ({pct(s['topic']['low'])} – {pct(s['topic']['high'])})",
                f"{pct(s['topic_unambiguous']['agreement'])} (n = {s['topic_unambiguous']['n']})",
                f"{s['topic']['macro_f1']:.2f}",
                f"{pct(s['urgency']['agreement'])} ({pct(s['urgency']['low'])} – {pct(s['urgency']['high'])})",
                pct(s["recall_high"]),
                pct(s["high_as_low"]),
                f"{s['needs_info'] / s['n']:.1%}",
                f"{s['escalated'] / s['n']:.1%}",
                f"{s['ms']:.0f}" if s["ms"] is not None else "-",
            ]
            for s in summaries
        ],
    )


INTRO = """# Evaluation report: triage results versus weak labels

The dataset is an IT support dataset. Its `queue` and `priority` columns serve as **weak
labels** through an explicit, documented mapping that was never shown to the classifier
(queue -> insurance topic, priority -> urgency). The labels are noisy and the mapping is
partly interpretive, so every number is a **plausibility signal, not an accuracy against
ground truth**. Four queues are unambiguous (Technical Support, IT Support, Service
Outages and Maintenance, Billing and Payments); they are reported separately. Intervals
are 95 % Wilson intervals. The majority-class baseline shows what a classifier that
always predicts the most frequent label would achieve.
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", action="append", required=True, metavar="DIR", help="run directory written by main.py (repeatable)")
    parser.add_argument("--label", action="append", default=None, help="one label per --results, same order")
    parser.add_argument("--out", default="outputs/eval_report.md", help="markdown report to write")
    parser.add_argument("--data", default=None, help="path to the dataset CSV (overrides TRIAGE_DATA_PATH)")
    args = parser.parse_args(argv)

    if args.data:
        os.environ["TRIAGE_DATA_PATH"] = args.data
    labels = args.label or [Path(path).name for path in args.results]
    if len(labels) != len(args.results):
        raise SystemExit("give exactly one --label per --results")

    frame = load_frame(Config())
    summaries, sections = [], []
    for label, directory in zip(labels, args.results):
        results, meta = load_run(Path(directory))
        df = joined_frame(results, frame)
        df.to_csv(Path(directory) / "eval_joined.csv", index=False, encoding="utf-8-sig")
        summary, lines = run_section(label, df, meta)
        summaries.append(summary)
        sections += lines

    report = [INTRO, "## Runs compared", "", comparison(summaries), ""] + sections
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"written {out}")
    print(comparison(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
