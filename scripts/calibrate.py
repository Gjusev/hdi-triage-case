"""Calibration diagnostics: thresholds, the pooling rule and keyword lists are chosen here.

Development tool, not part of the delivered workflow. It reads only the calibration split
and the labelled pool, never the evaluation sample, so wording and thresholds can be tuned
without leaking into the reported numbers (docs/ANALYSIS.md, Section 8).

Embeddings are cached under data/cache/, so an iteration on wording or thresholds takes
seconds instead of a minute.

    .venv\\Scripts\\python.exe scripts\\calibrate.py --out data/calib/report.txt
"""

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triage import wording  # noqa: E402
from triage.agent import TriageAgent  # noqa: E402
from triage.config import Config  # noqa: E402
from triage.data import load_split  # noqa: E402
from triage.embedder import Embedder  # noqa: E402
from triage.labels import (  # noqa: E402
    PRIORITY_TO_URGENCY,
    QUEUE_TO_TOPIC,
    UNAMBIGUOUS_QUEUES,
    Topic,
    Urgency,
)
from triage.tools.urgency import UrgencyScorer  # noqa: E402

TOPICS = [topic.value for topic in Topic]
LEVELS = [level.value for level in (Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH)]
SHORT = {
    "Policy/Contract": "Pol",
    "Claims/Damage": "Cla",
    "Billing/Payment": "Bil",
    "Technical/Online Access": "Tec",
    "Other": "Oth",
    "Low": "Low",
    "Medium": "Med",
    "High": "Hig",
}
RULES = ("max", "mean", "top2")
LINES: list[str] = []


def say(text: str = "") -> None:
    text = re.sub(r"np\.str_\(('(?:[^'\\]|\\.)*')\)", r"\1", str(text))  # tidy Counter output
    print(text)
    LINES.append(text)


def header(title: str) -> None:
    say("")
    say("=" * 12 + " " + title + " " + "=" * 12)


def detail(result, step: str) -> dict:
    """Detail of one trace entry, looked up by its name instead of its position."""
    return next(entry for entry in result.trace if entry.step == step).detail


def cached_vectors(embedder: Embedder, key: str, texts: list[str], cfg: Config) -> np.ndarray:
    cache_dir = Path(cfg.data_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:10]
    path = cache_dir / f"{key}_{cfg.embedding_model.replace('/', '_')}_{digest}.npy"
    if not path.exists():
        np.save(path, embedder.encode(texts))
    return np.load(path)


def class_scores(vectors: np.ndarray, blocks: dict[str, np.ndarray], rule: str):
    """(tickets, classes) matrix; every class is scored by its own descriptions."""
    labels = list(blocks)
    columns = []
    for label in labels:
        similarities = vectors @ blocks[label].T  # (tickets, descriptions of this class)
        if rule == "max":
            columns.append(similarities.max(axis=1))
        elif rule == "mean":
            columns.append(similarities.mean(axis=1))
        else:  # mean of the two best descriptions
            columns.append(np.sort(similarities, axis=1)[:, -2:].mean(axis=1))
    return np.column_stack(columns), labels


def top_two(scores: np.ndarray, labels: list[str]):
    order = np.argsort(-scores, axis=1)
    rows = np.arange(len(scores))
    names = np.array(labels)
    return names[order[:, 0]], scores[rows, order[:, 0]] - scores[rows, order[:, 1]], names[order[:, 1]]


def knn_vote(ticket_vectors: np.ndarray, pool_vectors: np.ndarray, pool_labels: np.ndarray, k: int):
    """Majority label among the k nearest pool tickets and how many agreed."""
    nearest = np.argpartition(-(ticket_vectors @ pool_vectors.T), k - 1, axis=1)[:, :k]
    labels = np.unique(pool_labels)
    votes = np.stack([(pool_labels[nearest] == label).sum(axis=1) for label in labels], axis=1)
    return labels[votes.argmax(axis=1)], votes.max(axis=1)


def acc(predicted, truth, mask=None) -> str:
    predicted, truth = np.asarray(predicted), np.asarray(truth)
    if mask is not None:
        predicted, truth = predicted[mask], truth[mask]
    return f"{(predicted == truth).mean():.3f}" if len(truth) else "-"


def table(title: str, truth, predicted, order: list[str]) -> None:
    say(f"\n  {title}  (rows: weak label, columns: predicted)")
    say("       " + "".join(f"{SHORT[c]:>6}" for c in order) + f"{'n':>7}{'recall':>8}")
    for row in order:
        counts = Counter(p for t, p in zip(truth, predicted) if t == row)
        total = sum(counts.values())
        recall = f"{counts[row] / total:.2f}" if total else "-"
        say(f"  {SHORT[row]:>4} " + "".join(f"{counts[c]:>6}" for c in order) + f"{total:>7}{recall:>8}")
    precisions = []
    for column in order:
        predicted_n = sum(1 for p in predicted if p == column)
        precisions.append(f"{sum(1 for t, p in zip(truth, predicted) if p == column and t == column) / predicted_n:.2f}" if predicted_n else "-")
    say("  prec " + "".join(f"{p:>6}" for p in precisions))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--show", type=int, default=4, help="misclassified examples per class")
    parser.add_argument("--out", default="data/calib/report.txt")
    parser.add_argument("--margin", type=float, default=None, help="override topic_margin")
    parser.add_argument("--urgency-margin", type=float, default=None)
    parser.add_argument("--agree", type=int, default=None, help="override knn_agree")
    args = parser.parse_args()

    overrides = {k: v for k, v in (("topic_margin", args.margin), ("urgency_margin", args.urgency_margin), ("knn_agree", args.agree)) if v is not None}
    cfg = Config().with_overrides(**overrides)
    tickets = load_split(cfg, "calibration", args.n)
    pool = load_split(cfg, "pool")
    embedder = Embedder(cfg)
    pool_vectors = cached_vectors(embedder, "pool", [p.text for p in pool], cfg)
    vectors = cached_vectors(embedder, f"calibration{args.n}", [t.text for t in tickets], cfg)
    agent = TriageAgent(cfg, embedder, pool, pool_vectors=pool_vectors)
    results = agent.triage_batch(tickets, vectors=vectors)

    weak_topic = np.array([QUEUE_TO_TOPIC[t.queue].value for t in tickets])
    weak_level = np.array([PRIORITY_TO_URGENCY[t.priority].value for t in tickets])
    unambiguous = np.array([t.queue in UNAMBIGUOUS_QUEUES for t in tickets])
    english = np.array([t.language_dataset == "en" for t in tickets])
    high = weak_level == "High"

    zero = np.array([r.zero_shot_topic.value for r in results])
    fused = np.array([r.topic.value for r in results])
    knn_topic, knn_agree = knn_vote(vectors, pool_vectors, np.array([p.topic.value for p in pool]), cfg.knn_k)
    zero_level = np.array([r.zero_shot_urgency.value if r.zero_shot_urgency else "Medium" for r in results])
    knn_level, knn_level_agree = knn_vote(vectors, pool_vectors, np.array([p.urgency.value for p in pool]), cfg.knn_k)
    fused_level = np.array([r.urgency.value for r in results])
    margins = np.array([r.topic_confidence for r in results])

    header("A. The pipeline as configured")
    say(f"overrides: {overrides or 'none'} | tickets {len(tickets)} | pool {len(pool)}")
    say(f"weak topic distribution: {dict(Counter(weak_topic).most_common())}")
    say(f"weak urgency distribution: {dict(Counter(weak_level).most_common())}")
    say(f"majority baselines: topic {acc(np.full(len(tickets), Counter(weak_topic).most_common(1)[0][0]), weak_topic)}  urgency {acc(np.full(len(tickets), Counter(weak_level).most_common(1)[0][0]), weak_level)}")
    for name, pred in (("zero-shot only", zero), ("kNN only      ", knn_topic), ("fused (agent) ", fused)):
        say(f"topic    {name}: all {acc(pred, weak_topic)}  unambiguous {acc(pred, weak_topic, unambiguous)}  en {acc(pred, weak_topic, english)}  de {acc(pred, weak_topic, ~english)}")
    for name, pred in (("zero-shot only", zero_level), ("kNN only      ", knn_level), ("fused (agent) ", fused_level)):
        say(f"urgency  {name}: all {acc(pred, weak_level)}  recall High {(pred[high] == 'High').mean():.3f}  High->Low {(pred[high] == 'Low').mean():.3f}  predicted {dict(Counter(pred).most_common())}")
    say(f"second opinion: ran {sum(r.second_opinion_ran for r in results) / len(results):.1%}, adopted {sum(r.second_opinion_adopted for r in results) / len(results):.1%}, uncertain {sum(r.topic_uncertain for r in results) / len(results):.1%}")
    say("urgency fusion rules: " + str(dict(Counter(r.fusion_rule for r in results).most_common())))
    say("actions: " + str(dict(Counter(r.next_action.value for r in results).most_common())))
    say("routing rules: " + str(dict(Counter(r.routing_rule for r in results).most_common())))
    table("Topic, zero-shot", weak_topic, zero, TOPICS)
    table("Topic, fused", weak_topic, fused, TOPICS)
    table("Urgency, zero-shot", weak_level, zero_level, LEVELS)
    table("Urgency, fused", weak_level, fused_level, LEVELS)

    say("\n  -- clarity gate --")
    blocked = [r for r in results if r.needs_more_info]
    say(f"blocked {len(blocked) / len(results):.1%}; reasons {dict(Counter(x for r in blocked for x in detail(r, 'clarity_gate')['reasons']))}")
    words = np.array([r.word_count for r in results])
    gap = np.array([detail(r, "clarity_gate")["vague"] - detail(r, "clarity_gate")["specific"] for r in results])
    for cut in (6, 8, 10, 12, 15):
        say(f"  min_words={cut:2d}: too_short {np.mean(words < cut):.1%}")
    for margin_value in (0.0, 0.005, 0.01, 0.02):
        gate = (gap > margin_value) & (margins < cfg.topic_margin)  # the gate blocks only when no topic is recognisable
        say(f"  clarity_margin={margin_value:.3f}: vague-blocked among tickets with >= 10 words {np.mean(gate[words >= 10]):.1%}")

    say("\n  -- safety net --")
    for category, pattern in wording.SAFETY_PATTERNS.items():
        hit = [i for i, t in enumerate(tickets) if pattern.search(t.text)]
        say(f"  {category}: {len(hit) / len(tickets):.1%}" + (f"   weak High among hits {np.mean(weak_level[hit] == 'High'):.2f}" if hit else "") + ("   e.g. " + " || ".join(tickets[i].text[:80] for i in hit[:2]) if hit else ""))

    say("\n  -- language (dataset column, agent language) --")
    say(f"  {dict(Counter((t.language_dataset, r.language) for t, r in zip(tickets, results)))}")
    odd = [(t.language_dataset, r.language, t.text[:70]) for t, r in zip(tickets, results) if r.language != t.language_dataset][:4]
    for item in odd:
        say(f"    {item}")

    header("B1. Topic: pooling rule, and which single description wins most often")
    flat = wording.flatten(wording.TOPIC_TEXTS, cfg.languages)
    blocks = {label: embedder.encode(texts) for label, texts in flat.items()}
    for rule in RULES:
        scores, labels = class_scores(vectors, blocks, rule)
        best, _, _ = top_two(scores, labels)
        say(f"  {rule:5s}: all {acc(best, weak_topic)}  unambiguous {acc(best, weak_topic, unambiguous)}  en {acc(best, weak_topic, english)}  de {acc(best, weak_topic, ~english)}  predicted {dict(Counter(best).most_common())}")
    winners = Counter()
    for vector in vectors:
        top_label, top_index, top_score = None, -1, -1.0
        for label, block in blocks.items():
            sims = block @ vector
            index = int(sims.argmax())
            if sims[index] > top_score:
                top_label, top_index, top_score = label, index, float(sims[index])
        winners[(top_label, top_index)] += 1
    for (label, index), count in winners.most_common(12):
        say(f"  {count:4d}  {SHORT[label]}  {flat[label][index][:95]}")

    header("B2. Topic: margin buckets and second-opinion grid (pipeline pooling)")
    scores_z, labels_z = class_scores(vectors, blocks, "top2")
    zs, gap_z, _ = top_two(scores_z, labels_z)
    say(f"  sanity: pipeline zero-shot equals recomputed zero-shot for {np.mean(zs == zero):.1%} of tickets")
    edges = [0, 0.003, 0.005, 0.01, 0.02, 0.03, 1.0]
    for low, high_edge in zip(edges, edges[1:]):
        mask = (gap_z >= low) & (gap_z < high_edge)
        say(f"  margin [{low:.3f}, {high_edge:.3f}): n={int(mask.sum()):4d}  zero-shot {acc(zs, weak_topic, mask)}  unambiguous {acc(zs, weak_topic, mask & unambiguous)}  kNN {acc(knn_topic, weak_topic, mask)}")
    say("  margin quantiles 10/25/50/75/90: " + str([round(float(x), 4) for x in np.quantile(gap_z, [0.1, 0.25, 0.5, 0.75, 0.9])]))
    say(f"  kNN agreement among the 5 neighbours: {dict(Counter(knn_agree).most_common())}")
    say("  topic_margin |  agree>=2  |  agree>=3  |  agree>=4     (each cell: accuracy all / unambiguous / uncertain share)")
    for threshold in (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02):
        cells = []
        for agree_at in (2, 3, 4):
            ran = gap_z < threshold
            confident = knn_agree >= agree_at
            trial = np.where(ran & confident, knn_topic, zs)
            cells.append(f"{acc(trial, weak_topic)} / {acc(trial, weak_topic, unambiguous)} / {(ran & ~confident).mean():.2f}")
        say(f"  {threshold:.4f}      " + "   |   ".join(cells))

    header("B3. Urgency: zero-shot pooling, a supervised probe, k, and the fusion grid")
    ublocks = {label: embedder.encode(texts) for label, texts in wording.flatten(wording.URGENCY_TEXTS, cfg.languages).items()}
    for rule in RULES:
        scores_u, labels_u = class_scores(vectors, ublocks, rule)
        best_u, _, _ = top_two(scores_u, labels_u)
        say(f"  zero-shot {rule:5s}: all {acc(best_u, weak_level)}  recall High {(best_u[high] == 'High').mean():.3f}  High->Low {(best_u[high] == 'Low').mean():.3f}  predicted {dict(Counter(best_u).most_common())}")
    from sklearn.linear_model import LogisticRegression

    pool_levels = np.array([p.urgency.value for p in pool])
    probe = LogisticRegression(max_iter=5000).fit(pool_vectors, pool_levels)
    probe_level = probe.predict(vectors)
    say(f"  logistic-regression probe trained on pool priority: all {acc(probe_level, weak_level)}  predicted {dict(Counter(probe_level).most_common())}")
    probe_topic = LogisticRegression(max_iter=5000).fit(pool_vectors, np.array([p.topic.value for p in pool]))
    probe_topic_level = probe_topic.predict(vectors)
    say(f"  logistic-regression probe trained on pool mapped queue: all {acc(probe_topic_level, weak_topic)}  unambiguous {acc(probe_topic_level, weak_topic, unambiguous)}")
    for k in (1, 3, 5, 9, 15):
        vote, _ = knn_vote(vectors, pool_vectors, pool_levels, k)
        say(f"  kNN k={k:2d}: all {acc(vote, weak_level)}  recall High {(vote[high] == 'High').mean():.3f}  High->Low {(vote[high] == 'Low').mean():.3f}  predicted {dict(Counter(vote).most_common())}")
    scores_u, labels_u = class_scores(vectors, ublocks, "top2")
    zs_u, zg_u, _ = top_two(scores_u, labels_u)
    say("  urgency_margin, agree | accuracy | recall High | High->Low | share High | rules")
    for threshold in (0.003, 0.005, 0.01, 0.02, 0.03):
        for agree_at in (3, 4):
            trial_cfg = cfg.with_overrides(urgency_margin=threshold, knn_agree=agree_at)
            pairs = [UrgencyScorer.fuse(Urgency(z), float(g), Urgency(k), int(a), trial_cfg) for z, g, k, a in zip(zs_u, zg_u, knn_level, knn_level_agree)]
            trial = np.array([p[0].value for p in pairs])
            rules = Counter(p[1] for p in pairs)
            say(f"  {threshold:.3f}, {agree_at} | {acc(trial, weak_level)} | {(trial[high] == 'High').mean():.3f} | {(trial[high] == 'Low').mean():.3f} | {(trial == 'High').mean():.3f} | {dict(rules.most_common())}")

    header("C. Misclassified examples (zero-shot topic)")
    for topic in TOPICS:
        say(f"\n  -- weak {topic} --")
        shown = 0
        for i in np.where((zero != topic) & (weak_topic == topic))[0]:
            if shown >= args.show:
                break
            scores = sorted(detail(results[i], "topic").items(), key=lambda kv: -kv[1])[:2]
            say(f"  [{tickets[i].language_dataset} | {tickets[i].priority} | {tickets[i].queue}] {scores[0][0]} {scores[0][1]:.3f} > {scores[1][0]} {scores[1][1]:.3f}")
            say(f"     {tickets[i].text[:170]}")
            shown += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
