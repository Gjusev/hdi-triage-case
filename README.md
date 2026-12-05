# Insurance Support Ticket Triage Agent

Take-home assignment for HDI (AI Engineer – Schwerpunkt Automatisierung). A small, fully
local, agentic workflow in Python that reads support tickets, classifies topic and
urgency, suggests the next action, asks for missing information, and records **why** it
decided something for every ticket. Only free and open-source libraries and models; no
LLM, no GPU, no API keys, no SaaS.

| Document | Content |
|---|---|
| `docs/TECHNICAL_DOCUMENT.md` (and `.pdf`) | answers to the questionnaire A–F of the assignment |
| `docs/ANALYSIS.md` | problem interpretation, dataset inspection, design decisions, calibration evidence |
| `docs/INTERVIEW_NOTES.md` | likely interview questions with short answers |
| `docs/calibration_report.txt` | the calibration run behind every threshold |
| `outputs/eval_report.md` | weak-label evaluation of the 2,000-ticket runs |

## What the agent does

For every ticket it produces a validated `TriageResult`:

| Field | Values |
|---|---|
| `topic` | Policy/Contract · Claims/Damage · Billing/Payment · Technical/Online Access · Other |
| `urgency` | Low · Medium · High |
| `next_action` | faq_self_service · create_or_update_claim · forward_to_billing · forward_to_technical_support · escalate_to_human_supervisor · request_more_information |
| `needs_more_info` + `clarification_questions` | blocked tickets and the questions the customer gets, in the ticket's language |
| `notes` | one evidence-based sentence per decision |
| `trace` | which of the eight steps ran, which were skipped, and why |

## How it works

```
main.py ──► triage/agent.py (orchestrator, records the trace)
             1 language          lingua detector; channel metadata only as fallback
             3 clarity gate      < 10 words, or vague with no recognisable topic → request information
             2 topic             E5 embeddings vs. insurance-worded class texts (EN + DE)
             4 second opinion    kNN over 2,000 labelled tickets, only if the topic margin is low
             5 urgency           zero-shot urgency texts + kNN vote; disagreements resolve upwards
             6 reference slots   missing policy number / date / error → templated questions
             7 safety net        fraud, legal, regulator, data breach, complaint → escalate
             8 routing           deterministic table (R1–R10) → next action
```

Models classify (topic, urgency, clarity, language); rules decide and explain (routing,
safety net, questions). Each step has its own tool module and returns a Pydantic model.

## Setup

1. **Python 3.12** (tested with 3.12.12).
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the dependencies (CPU-only `torch`, about 1 GB in total):
   ```powershell
   pip install -r requirements.txt
   ```
4. Nothing else to install. The embedding model
   [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small)
   (MIT licence, about 470 MB) is downloaded automatically by `sentence-transformers` on
   the first run and cached under `~/.cache/huggingface`.

## Get the dataset

The dataset is **not** part of the repository (`data/` is git-ignored).

**Option A – Kaggle CLI** (needs the API token from kaggle.com/settings as
`%USERPROFILE%\.kaggle\kaggle.json`):

```powershell
pip install kaggle
kaggle datasets download tobiasbueck/multilingual-customer-support-tickets/14 -f aa_dataset-tickets-multi-lang-5-2-50-version.csv -p data --unzip
```

**Option B – browser**: download
[tobiasbueck/multilingual-customer-support-tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets)
and copy `aa_dataset-tickets-multi-lang-5-2-50-version.csv` into a new folder `data/`.

The file can live anywhere else, too: pass `--data path\to\file.csv` or set the
environment variable `TRIAGE_DATA_PATH`.

## Run

```powershell
python main.py --n 20                          # pilot: the first 20 deliverable tickets
python main.py                                 # deliverable: 250 tickets -> outputs/
python main.py --split eval --out outputs/eval_e5small      # 2,000-ticket evaluation
python main.py --split eval --model intfloat/multilingual-e5-base --out outputs/eval_e5base
python evaluate.py --results outputs/eval_e5small --label e5-small --results outputs/eval_e5base --label e5-base --out outputs/eval_report.md
```

The first two commands share `outputs/checkpoint.jsonl`: the pilot's 20 results are reused,
which also demonstrates the resume behaviour (results are written line by line, an
interrupted run continues where it stopped). Use `--fresh` to start over.

Measured on a Ryzen 5 7600X, CPU only: model load 7 s, indexing the 2,000 pool tickets
about 30 s, then **about 20 ms per ticket** (250 tickets in 6 s, 2,000 tickets in 33 s).

| Option | Meaning | Default |
|---|---|---|
| `--split` | `deliverable` (250), `eval` (2,000, contains the deliverable) or `calibration` (1,000) | deliverable |
| `--n` | only the first n tickets of the split | all |
| `--lang` | `both`, `en` or `de` (dataset language column) | both |
| `--out` | output directory | `outputs` |
| `--model` | sentence-transformers model id or path | `intfloat/multilingual-e5-small` |
| `--data` | path to the dataset CSV | `data/…` or `TRIAGE_DATA_PATH` |
| `--no-pool` | pure zero-shot, no kNN second opinion | off |
| `--seed` | seed of the data splits | 42 |
| `--fresh` | ignore an existing checkpoint | off |
| `--show`, `--quiet` | examples to print / no progress bar and examples | 3 / off |

## Output

`main.py` writes three files to the output directory:

- **`triage_results.csv`** – one row per ticket: `ticket_id, language, snippet, topic,
  urgency, next_action, needs_more_info, topic_confidence, clarification_questions, notes,
  self_service_key, zero_shot_topic, zero_shot_urgency, knn_urgency, topic_uncertain,
  routing_rule, safety_categories` (UTF-8 with BOM, opens in Excel).
- **`triage_results.json`** – the same plus the full `trace` and the configuration.
- **`run_meta.json`** – split, sizes, library versions, timing.

`ticket_id` is `R` + the row number of the pinned CSV (the dataset has no id column);
`body_hash` in the JSON is a short hash of the cleaned text for verification. The
`topic_confidence` column is the cosine margin between the two best classes, not a
probability.

Example (from `outputs/triage_results.json`):

```json
{
  "ticket_id": "R00322",
  "language": "en",
  "topic": "Technical/Online Access",
  "urgency": "Medium",
  "next_action": "forward_to_technical_support",
  "needs_more_info": false,
  "topic_confidence": 0.0362,
  "clarification_questions": [
    "Which error message or error code did you see?",
    "When did the issue occur (date and time)?",
    "Please add your policy or contract number (or customer number) so we can match your request."
  ],
  "notes": "Topic Technical/Online Access (margin 0.036 over Claims/Damage). Urgency Medium: urgency descriptions and nearest labelled tickets (3 Medium, 2 High) agree. Reference data missing (error, date, reference): clarification questions attached, triage not blocked. R8b: Technical/Online Access, Medium: forward to technical support.",
  "trace": [
    {"step": "language", "ran": true, "reason": "detected en (1.00)"},
    {"step": "topic", "ran": true, "reason": "Technical/Online Access, margin 0.036 over Claims/Damage"},
    {"step": "clarity_gate", "ran": true, "reason": "passed"},
    {"step": "second_opinion", "ran": false, "reason": "not needed: margin above threshold"},
    {"step": "urgency", "ran": true, "reason": "Medium (agree_low_confidence)"},
    {"step": "reference_slots", "ran": true, "reason": "missing: error, date, reference"},
    {"step": "safety_net", "ran": false, "reason": "no signal"},
    {"step": "routing", "ran": true, "reason": "R8b: Technical/Online Access, Medium: forward to technical support"}
  ]
}
```

## Configuration

All thresholds live in `triage/config.py` and were calibrated on a held-out split of
1,000 tickets (`scripts/calibrate.py`, report in `docs/calibration_report.txt`):

| Parameter | Value | Meaning |
|---|---|---|
| `embedding_model` | `intfloat/multilingual-e5-small` | sentence-transformers model |
| `pooling` | `top2` | class score = mean of its two best class texts |
| `language_confidence` | 0.5 | below: detector unsure, channel metadata is used |
| `min_words` | 10 | shorter tickets are blocked as having no identifiable problem |
| `clarity_margin` | 0.0 | "vague" similarity above "specific" similarity blocks, only when no topic is recognisable |
| `topic_margin` | 0.0075 | below: the kNN second opinion is consulted |
| `knn_k` / `knn_agree` | 5 / 3 | neighbours asked / plurality needed to adopt their topic |
| `urgency_margin` | 0.02 | below: the zero-shot urgency is "not confident" |

Environment variables: `TRIAGE_DATA_PATH` (dataset path). No other secrets or keys.

## Evaluation and tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -q                      # 42 unit tests (fake embedder) + 10 scenario tests (real model)
python -m pytest -q -m "not integration"  # unit tests only, 2 seconds
python scripts\inspect_dataset.py         # dataset profile quoted in docs/ANALYSIS.md
python scripts\calibrate.py               # calibration diagnostics (held-out calibration split)
```

The scenario tests run the real model on hand-written tickets the dataset does not
contain: normal English and German tickets, `"help!!"`, a long multi-issue ticket, spam,
an out-of-scope request, a Spanish ticket, storm damage, suspected fraud and a simple
coverage question.

### Results on 2,000 held-out tickets (full report: `outputs/eval_report.md`)

| Measurement | E5-small (delivered) | E5-base (ablation) |
|---|---|---|
| Topic agreement (majority baseline 45.2 %) | **52.8 %** (95 % CI 50.6–55.0) | 52.5 % |
| Topic agreement on unambiguous queues (n = 1,101) | **74.5 %** | 70.7 % |
| Topic agreement, zero-shot only | 49.2 % | 50.8 % |
| Urgency agreement (baseline 39.0 %) | 43.2 % | 43.6 % |
| Weak High recalled as High | 54.7 % | 52.8 % |
| Needs more information | 2.7 % | 7.0 % |
| Escalated | 20.1 % | 18.6 % |
| ms per ticket | 16 | 54 |

Deliverable (250 tickets): 52 % forwarded to technical support, 21 % escalated, 16 %
FAQ/self-service, 5 % asked for more information, 5 % forwarded to billing, 1 % claim.

The dataset's `queue` and `priority` are only **weak labels** under a documented mapping;
agreement is a plausibility signal, not an accuracy (details in `docs/ANALYSIS.md`).

## Project layout

```
main.py                  CLI: load a subset, run the agent, write results, resume
evaluate.py              weak-label evaluation and markdown report
triage/
  agent.py               orchestrator: order of the steps, conditions, trace, notes
  config.py              model, splits, calibrated thresholds
  data.py                load pinned CSV, surrogate ids, reproducible splits
  preprocessing.py       unescape, strip HTML, collapse whitespace, snippet, hash
  embedder.py            sentence-transformers wrapper (unit vectors, "query: " prefix)
  language.py            lingua detector
  schemas.py             Pydantic model per step + TriageResult
  wording.py             class texts, questions, slot patterns, safety-net patterns
  labels.py              topics, urgencies, actions, weak-label mapping
  tools/zeroshot.py      similarity to class texts (top2 pooling)
  tools/knn.py           cosine kNN over the labelled pool
  tools/topic.py         topic + second opinion
  tools/urgency.py       urgency fusion
  tools/missing_info.py  clarity gate, reference slots, safety check
  tools/routing.py       deterministic routing table R1–R10
scripts/                 inspect_dataset.py, calibrate.py, export_pdf.py
tests/                   unit tests, scenario tests
outputs/                 triage_results.csv/.json (250 tickets), eval runs, eval_report.md
docs/                    technical document, analysis, interview notes, calibration report
```

## Notes

- **Reproducibility:** fixed seed, pinned dataset version (14), pinned library versions,
  deterministic CPU inference, and a named model with its revision on the Hugging Face
  Hub (`intfloat/multilingual-e5-small`, commit `614241f6`; the E5-base ablation uses
  commit `d1287505`). A checkpoint written with a different configuration is refused on
  resume.
- **Data protection:** everything runs locally; result files store a 160-character
  snippet, traces store scores instead of text; the dataset is synthetic and holds no
  personal data.
- **Deliverable:** `outputs/triage_results.csv` and `.json` contain 250 tickets; the
  2,000-ticket evaluation runs are in `outputs/eval_e5small` and `outputs/eval_e5base`.
