"""CLI entry point: load a subset of the dataset, run the triage agent, write the results.

    python main.py                       # deliverable: 250 tickets -> outputs/
    python main.py --n 20                # pilot on the first 20 of those tickets
    python main.py --split eval --out outputs/eval_e5small
    python main.py --split eval --model intfloat/multilingual-e5-base --out outputs/eval_e5base

Results are written incrementally to <out>/checkpoint.jsonl, one line per ticket, so an
interrupted run resumes where it stopped. At the end the checkpoint becomes
triage_results.csv, triage_results.json and run_meta.json (configuration, versions, timing).
"""

import argparse
import importlib.metadata as metadata
import json
import logging
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from triage.config import DEFAULT_EMBEDDING_MODEL, Config
from triage.data import load_split
from triage.schemas import TriageResult

LOG = logging.getLogger("main")
_PACKAGES = (
    "sentence-transformers",
    "transformers",
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "lingua-language-detector",
    "pydantic",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Triage a batch of support tickets.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--split", choices=("deliverable", "eval", "calibration"), default="deliverable", help="which reproducible sample to triage")
    parser.add_argument("--n", type=int, default=None, help="use only the first n tickets of the split")
    parser.add_argument("--lang", choices=("both", "en", "de"), default="both", help="restrict the sample to one language")
    parser.add_argument("--out", default="outputs", help="output directory")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL, help="sentence-transformers model name or path")
    parser.add_argument("--data", default=None, help="path to the dataset CSV (overrides TRIAGE_DATA_PATH)")
    parser.add_argument("--seed", type=int, default=42, help="random seed behind the data splits")
    parser.add_argument("--no-pool", action="store_true", help="no kNN second opinion: pure zero-shot")
    parser.add_argument("--show", type=int, default=3, help="print the first n triaged tickets")
    parser.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
    parser.add_argument("--quiet", action="store_true", help="no progress bar, no examples")
    return parser


def config_dict(cfg: Config) -> dict:
    return json.loads(json.dumps(asdict(cfg)))


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return out


def read_checkpoint(path: Path, cfg: Config, fresh: bool) -> dict[str, TriageResult]:
    """Results of an interrupted earlier run, so that the run can resume.

    A checkpoint written with another configuration is refused, because mixing two runs
    would silently corrupt the output.
    """
    if fresh or not path.exists():
        return {}
    results: dict[str, TriageResult] = {}
    with path.open(encoding="utf-8") as handle:
        meta = json.loads(handle.readline())
        if meta.get("config") != config_dict(cfg):
            raise SystemExit(f"{path} was written with a different configuration (model, seed, split sizes, thresholds or output directory). Use --fresh.")
        for line in handle:
            if line.strip():
                result = TriageResult.model_validate_json(line)
                results[result.ticket_id] = result
    LOG.info("resuming: %d tickets already done", len(results))
    return results


def write_outputs(out_dir: Path, results: list[TriageResult], cfg: Config, run: dict) -> None:
    import pandas as pd

    pd.DataFrame([r.to_csv_row() for r in results]).to_csv(out_dir / "triage_results.csv", index=False, encoding="utf-8-sig")
    payload = {"config": config_dict(cfg), "run": run, "results": [r.model_dump(mode="json") for r in results]}
    (out_dir / "triage_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "run_meta.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


def print_example(result: TriageResult) -> None:
    print(f"\n[{result.ticket_id}] ({result.language}) {result.snippet}")
    print(f"  topic:    {result.topic.value}   urgency: {result.urgency.value}   next action: {result.next_action.value}")
    extra = f"   self-service: {result.self_service_key}" if result.self_service_key else ""
    print(f"  needs more info: {result.needs_more_info}{extra}")
    for question in result.clarification_questions:
        print(f"  question: {question}")
    print(f"  notes:    {result.notes}")
    steps = " -> ".join(step.step if step.ran else f"{step.step} (skipped)" for step in result.trace)
    print(f"  trace:    {steps}")


def print_summary(results: list[TriageResult], seconds: float, n_new: int, out_dir: Path) -> None:
    def share(counter: Counter) -> str:
        total = sum(counter.values())
        return ", ".join(f"{key} {count / total:.0%}" for key, count in counter.most_common())

    print("\n== Summary ==")
    print(f"tickets: {len(results)}")
    print(f"topic:   {share(Counter(r.topic.value for r in results))}")
    print(f"urgency: {share(Counter(r.urgency.value for r in results))}")
    print(f"action:  {share(Counter(r.next_action.value for r in results))}")
    print(f"needs more information: {sum(r.needs_more_info for r in results) / len(results):.1%}")
    if n_new:
        print(f"time:    {seconds:.1f} s for {n_new} tickets = {seconds / n_new * 1000:.0f} ms per ticket")
    print(f"written: {out_dir / 'triage_results.csv'}, triage_results.json, run_meta.json")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide the per-request lines of the Hub client
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.data:
        os.environ["TRIAGE_DATA_PATH"] = args.data

    cfg = Config().with_overrides(embedding_model=args.model, seed=args.seed, out_dir=args.out)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "checkpoint.jsonl"

    from triage.agent import TriageAgent
    from triage.embedder import Embedder

    tickets = load_split(cfg, args.split, args.n, args.lang)
    LOG.info("split '%s': %d tickets", args.split, len(tickets))

    # The checkpoint is read before the model is loaded, so that a checkpoint from another
    # configuration is refused at once instead of after loading the model and the pool.
    done = read_checkpoint(checkpoint, cfg, args.fresh)
    pending = [t for t in tickets if t.ticket_id not in done]
    all_results = dict(done)

    t0 = time.perf_counter()
    embedder = Embedder(cfg)
    seconds_model = time.perf_counter() - t0
    t0 = time.perf_counter()
    pool = None if args.no_pool else load_split(cfg, "pool")
    agent = TriageAgent(cfg, embedder, pool)
    seconds_pool = time.perf_counter() - t0
    LOG.info("%s loaded in %.1f s; pool of %d labelled tickets indexed in %.1f s", cfg.embedding_model, seconds_model, len(pool or []), seconds_pool)

    from tqdm import tqdm

    t0 = time.perf_counter()
    with checkpoint.open("a" if done else "w", encoding="utf-8") as handle:
        if not done:
            handle.write(json.dumps({"config": config_dict(cfg)}) + "\n")

        def on_result(result: TriageResult) -> None:
            handle.write(result.model_dump_json() + "\n")
            handle.flush()
            all_results[result.ticket_id] = result
            bar.update(1)

        with tqdm(total=len(pending), unit="ticket", disable=args.quiet, ncols=80) as bar:
            agent.triage_batch(pending, on_result=on_result)
    seconds = time.perf_counter() - t0

    results = sorted(all_results.values(), key=lambda r: r.ticket_id)
    run = {
        "split": args.split,
        "n": len(results),
        "n_resumed": len(done),
        "language_filter": args.lang,
        "knn_pool_size": None if args.no_pool else len(pool or []),
        "versions": versions(),
        "timing_seconds": {
            "model_load": round(seconds_model, 2),
            "pool_build": round(seconds_pool, 2),
            "triage_new_tickets": round(seconds, 2),
            "per_ticket_ms": round(seconds / len(pending) * 1000, 2) if pending else 0.0,
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_outputs(out_dir, results, cfg, run)
    if not args.quiet:
        for result in results[: args.show]:
            print_example(result)
        print_summary(results, seconds, len(pending), out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
