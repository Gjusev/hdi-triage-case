# Analysis: Insurance Support Ticket Triage Agent

Working document for the HDI take-home assignment. It records how the problem was
interpreted, what the dataset actually contains, which decisions were taken and why, and
what the calibration measured. The technical document (`TECHNICAL_DOCUMENT.md`) answers
the official questionnaire A–F and reuses the results established here.

Every dataset number below can be reproduced with `python scripts/inspect_dataset.py`;
every calibration number with `python scripts/calibrate.py` (the frozen run is saved as
`calibration_report.txt` next to this file).

---

## 1. Problem interpretation

An insurer receives customer tickets through one inbox. Today a human reads each ticket
and decides three things: *what is it about*, *how urgent is it*, and *who should act
next*. The agent automates this first triage step. It does **not** answer the customer
and it does **not** decide a claim. It produces a structured suggestion that a human or a
downstream workflow can act on:

| Output | Values | Consumer |
|---|---|---|
| Topic | Policy/Contract, Claims/Damage, Billing/Payment, Technical/Online Access, Other | Routing |
| Urgency | Low, Medium, High | Prioritisation |
| Next action | FAQ/self-service, create/update claim, forward to billing, forward to technical support, escalate to human supervisor, request more information | Workflow engine |
| Notes + trace | evidence-based explanation and the list of executed steps | Agent, auditor |

The design principle is **assist, decide safely**: a wrong automation costs more than no
automation, so every case the system is unsure about is handed to a human.

### The "treat IT tickets as insurance tickets" instruction

The dataset contains business-to-business IT support tickets (SaaS platforms, hospital
IT, CRM integrations). The assignment asks to treat them as insurance tickets. This
prototype takes that instruction literally at the **content level**: the classifier reads
only the customer's words and maps them to the five insurance topics through
insurance-worded class descriptions. The dataset's own `queue` column is never shown to
the classifier; it is used only afterwards as a weak reference to check whether the
assignments are plausible (Section 5).

The line between the two large classes follows that reading: **Policy/Contract is asking
about or changing the product; Technical/Online Access is something that does not work.**

---

## 2. Assumptions about ticket types, urgency and processes

**Topics** (what the ticket is about):

- *Policy/Contract*: coverage questions, terms, contract changes, cancellations, product
  questions, documentation requests, feature requests.
- *Claims/Damage*: a damage event or loss is reported, or the customer asks for
  compensation, reimbursement, replacement or the status of a claim.
- *Billing/Payment*: invoices, premium debits, wrong or duplicate charges, prices, payment
  methods.
- *Technical/Online Access*: cannot log in, portal or app down or faulty, error messages,
  outages, security incidents on the online channels.
- *Other*: everything outside insurance service (HR, marketing, sales, spam, unrelated).

**Urgency** (cost of waiting one more day):

- *High*: the customer is blocked right now, or money, data, health or a legal position
  is at risk (damage ongoing, large wrong debit, portal down during a claim deadline,
  suspected fraud, legal threat, regulator complaint).
- *Medium*: a real problem that needs a fix soon, but a workaround exists.
- *Low*: information, feedback, feature requests, routine changes without a deadline.

**Processes** assumed behind the actions: a knowledge-base team maintains FAQs; a
billing team handles invoices and payments; a technical team runs the online channels;
claims handlers create and update claims; supervisors handle everything sensitive or
unclear; a "request information" step sends questions back to the customer.

**Cost asymmetry.** Missing an urgent ticket is far more expensive than escalating a
non-urgent one. Where the two urgency signals disagree, the agent therefore takes the
**higher** level, and unclear cases go to a human.

---

## 3. Dataset inspection

Source: Kaggle `tobiasbueck/multilingual-customer-support-tickets`, version 14
(2025-12-02), licence CC BY 4.0, tagged *synthetic* by its author.

The dataset ships five CSV files. Only one is used:

| File | Rows | Verdict |
|---|---|---|
| `aa_dataset-tickets-multi-lang-5-2-50-version.csv` | 28,587 | **used** (current, richest, EN + DE) |
| `dataset-tickets-multi-lang-4-20k.csv` | 20,000 | older version, 8,399 bodies shared with the main file |
| `dataset-tickets-german_normalized_50_5_2.csv` | 13,178 | different taxonomy (43 industry queues, 5 priority levels), no body overlap |
| `dataset-tickets-german_normalized.csv` | 2,125 | older variant of the above |

Columns of the used file: `subject, body, answer, type, queue, priority, language,
version, tag_1 … tag_8`. There is **no ticket ID column**; the row number of the pinned
file is used as a stable surrogate (plus a hash of the text).

| Aspect | Measured | Consequence |
|---|---|---|
| Languages | `en` 16,338 (57.2 %), `de` 12,249 (42.8 %); nothing else, although the Kaggle description mentions ES/FR/PT | EN + DE covers the file completely |
| German share per queue | 39.6 % – 44.1 % in every queue and ~43 % in every priority class | Language is independent of topic and urgency |
| **Language column vs. text** | 128 of 428 calibration tickets labelled `de` are written in English | The detector must lead; the column is a fallback only |
| Priority | medium 40.3 %, high 39.1 %, low 20.6 % | "Critical" from the description is called `high` |
| Queue | Technical Support 29.3 %, Product Support 18.4 %, Customer Service 14.9 %, IT Support 12.0 %, Billing and Payments 9.8 %, Returns and Exchanges 5.0 %, Service Outages and Maintenance 4.0 %, Sales and Pre-Sales 3.2 %, Human Resources 2.0 %, General Inquiry 1.4 % | 10 classes, imbalanced |
| Type | Incident 40.1 %, Request 28.6 %, Problem 21.0 %, Change 10.2 % | not used |
| Empty subject | 3,838 rows (13.4 %) | body must be the primary field |
| Body length | median 52–55 words; 1st percentile 4–5 words; maximum 175 words | no long tickets exist; 1.0 % have fewer than 10 words (subject + body) |
| Duplicate bodies | 0 | — |
| Personal data | 0 e-mail addresses, 1 phone-like string, **0 policy, contract or order numbers** | "no policy number" cannot be a criterion (Section 7) |
| Claim-like wording (EN keywords) | 144 rows, 89 of them in English (0.5 % of the English rows) | the Claims/Damage class is barely present in the data |

### Data quality findings

1. **Queue labels are noisy.** "Returns and Exchanges" contains IT-security questions,
   "Human Resources" contains data-breach reports, "Service Outages" contains marketing
   inquiries. Weak-label agreement is therefore a plausibility signal, **not an accuracy
   score**.
2. **The priority column carries little text signal.** A supervised logistic-regression
   probe trained on 2,000 labelled tickets reaches 46.7 % against a 40.5 % majority
   baseline (Section 8). Urgency cannot be validated properly with this dataset.
3. **Encoding artefacts:** literal `\n` sequences and `<br>` tags inside bodies; a few
   texts lost their spaces ("Thecompanyisincapableof…").
4. The `answer` column holds the agent's resolution. It exists only *after* handling and
   would leak the outcome, so it is excluded from the model input.
5. **The language column is wrong for part of the data.** On the calibration split, 128 of
   428 tickets labelled `de` are written in English (30 %). The text detector is right and
   the column is not, which is why detection leads and metadata is only a fallback.

---

## 4. Subset, language and fields

- **File:** the main file only, pinned to dataset version 14 for reproducibility.
- **Languages:** EN **and** DE. German is 43 % of the file, HDI is a German insurer,
  and the embedding model is multilingual, so there is no cost.
- **Samples** (all disjoint, seed 42, stratified by language × queue unless noted):

| Split | Size | Purpose |
|---|---|---|
| Deliverable | 250 | the file required by the assignment (`outputs/triage_results.csv/.json`) |
| Evaluation | 2,000 (contains the 250) | stable confusion matrices and confidence intervals |
| Few-shot pool | 2,000, stratified by priority | labelled neighbours for the kNN second opinion |
| Calibration | 1,000 | choosing thresholds and wording; never used for reporting |

- **Model input:** cleaned `subject` + `body`. The `language` column is only a fallback
  for the language detector. `queue`, `priority`, `type`, `tags` and `answer` never reach
  the classifier; `queue` and `priority` are used by `evaluate.py` and, through the pool,
  as weak labels for the kNN second opinion.
- **Language of outputs:** clarification questions are customer-facing and written in the
  ticket's language; notes are internal and written in English.

---

## 5. Weak-label mapping (evaluation only)

| Dataset queue | Insurance topic | Rationale |
|---|---|---|
| Technical Support | Technical/Online Access | direct |
| IT Support | Technical/Online Access | access, infrastructure, accounts |
| Service Outages and Maintenance | Technical/Online Access | online channels unavailable |
| Billing and Payments | Billing/Payment | direct |
| Returns and Exchanges | Claims/Damage | damaged or defective goods play the role of a claim |
| Product Support | Policy/Contract | questions about the product ≈ coverage |
| Customer Service | Policy/Contract | policy service requests |
| Sales and Pre-Sales | Policy/Contract | quotes are pre-contract |
| Human Resources | Other | out of scope |
| General Inquiry | Other | out of scope |

Weak-label distribution: Technical 45.3 %, Policy 36.5 %, Billing 9.8 %, Claims 5.0 %,
Other 3.4 %. Urgency reference: `low/medium/high → Low/Medium/High`.

Only the first four rows are unambiguous (55.0 % of rows), and even they are lopsided:
82 % of the unambiguous tickets belong to the three technical queues, so a constant
"Technical" classifier scores 82 % there while never finding a Billing ticket. Topic
agreement is therefore reported (a) on all tickets, (b) on the unambiguous queues, and
(c) with per-class recall, precision and macro F1, next to the majority baseline.

---

## 6. Architecture

```
main.py (CLI)
  └─ triage/data.py           load pinned CSV, surrogate ids, clean, reproducible splits
  └─ triage/agent.py          orchestrator: decides which steps run, records a trace
       ├─ language            lingua detector; metadata only as fallback
       ├─ topic tool          zero-shot similarity to insurance-worded class texts (EN+DE)
       ├─ clarity gate        word count + embedding similarity (specific vs. vague) + topic margin
       ├─ second opinion      kNN over 2,000 labelled pool tickets (only on a low margin)
       ├─ urgency tool        zero-shot urgency texts + kNN over pool priority, fused
       ├─ reference slots     non-blocking check for policy / date / error mentions
       ├─ safety net          small EN+DE keyword list (fraud, legal, regulator, breach, complaint)
       └─ routing             deterministic table: topic + urgency + completeness → action
  └─ outputs/                 triage_results.csv, triage_results.json (with traces), run_meta.json
evaluate.py                    weak-label agreement, confusion matrices, distributions
scripts/calibrate.py           threshold and wording diagnostics (calibration split only)
scripts/inspect_dataset.py     the dataset profile of Section 3
tests/                         42 unit tests (fake embedder) + 10 scenario tests (real model)
```

### Where models are used and where rules are used

| Step | Technique | Type |
|---|---|---|
| Language | `lingua` n-gram models | model |
| Topic | `intfloat/multilingual-e5-small`; cosine similarity to 4 class texts per language | model |
| Clarity gate | similarity to "specific" vs. "vague" descriptions, plus the topic margin | model (+ word-count heuristic as complement) |
| Second opinion | kNN (k = 5) over 2,000 labelled pool embeddings | model (few-shot) |
| Urgency | similarity to urgency descriptions **and** kNN over pool `priority` | model (zero-shot + few-shot) |
| Reference slots | regular expressions | rule (complement) |
| Safety net | keyword list | rule (complement) |
| Routing | if/else table | rule (deliberately: it must be auditable) |
| Notes, questions | templates filled from the signals | rule (no generative model) |

No step is purely rule-based except routing, the safety net and the templates: **models
classify, rules decide and explain.**

### Why no LLM

The assignment accepts "embeddings, zero-shot or few-shot classification" as model-based
methods. A fully embedding-based pipeline was chosen deliberately: it is deterministic
and reproducible, it runs on a CPU in about 20 ms per ticket, no text leaves the process,
and every label can be traced to a similarity with a written, reviewable class
description. The price is the absence of free-text reasoning: notes are assembled from
the signals and clarification questions are templates. An LLM is the natural upgrade for
these two outputs and for urgency (technical document, part F).

---

## 7. Decision logic of the agent

Executed top to bottom for every ticket; each step appends an entry to the trace.

1. **Language.** The detector decides. Below a confidence of 0.5 the metadata language of
   the channel is used if there is one, otherwise the language is "undetermined".
2. **Topic.** Cosine similarity to every class text. A class is scored by the mean of its
   two best texts ("top2" pooling); `margin = best class score − second-best`.
3. **Clarity gate.** Fewer than 10 words blocks the ticket. A higher similarity to "vague"
   than to "specific" descriptions blocks it too, but only when no topic is recognisable
   (zero-shot margin below 0.0075): a short question with a clear topic is actionable.
   Either way `needs_more_info = True`.
4. **Second opinion (conditional).** If the margin is below 0.0075 and the ticket is not
   blocked, the five nearest labelled pool tickets vote. A plurality of 3 adopts their
   topic; otherwise the topic is marked *uncertain*.
5. **Urgency (skipped for blocked tickets).** Zero-shot level and margin, kNN vote over
   pool `priority`. Fusion: the same label → keep it; only one signal confident → that
   one; otherwise the **higher** level (cost asymmetry).
6. **Reference slots (non-blocking).** Missing policy reference, date or error message
   become templated questions, at most three, in the ticket's language. An uncertain
   topic additionally asks what the request is about.
7. **Safety net.** Keyword categories: fraud, legal, regulator, data breach, complaint.
8. **Routing.** The table below, checked top to bottom.

| # | Condition | Next action |
|---|---|---|
| R1 | language detected but unsupported (no templates) | escalate to human supervisor |
| R2 | safety-net signal | escalate to human supervisor |
| R3 | needs more information | request more information |
| R4 | language undetermined on an otherwise usable text | escalate to human supervisor |
| R5 | topic still uncertain after the second opinion | escalate to human supervisor |
| R6 | Claims/Damage | High → escalate; otherwise create or update claim |
| R7 | Billing/Payment | Low → FAQ/self-service; otherwise forward to billing |
| R8 | Technical/Online Access | Low → FAQ/self-service; otherwise forward to technical support |
| R9 | Policy/Contract | Low/Medium → FAQ/self-service; High → escalate |
| R10 | Other | Low → FAQ/self-service; Medium/High → escalate |

Two refinements were made to the table agreed before implementation, both prompted by
the calibration split: the unsupported-language rule comes first (a human must handle a
ticket for which no template exists, whatever its clarity), and the safety net is checked
before the clarification request ("my lawyer will contact you" needs a supervisor, not a
form question). R4 exists because a long text in an undetermined language cannot be
answered with a template either.

### Why "needs more information" is semantic

The assignment names "no product, no policy number" as examples of missing information.
Applied literally, that rule flags **every** ticket of this dataset, because not a single
one contains a policy number. The criterion is therefore reinterpreted as *semantic
completeness*: triage is blocked only when the text contains no identifiable problem or
request. A missing policy number is not ignored; it becomes a non-blocking clarification
question attached to an otherwise actionable ticket, which is what a human agent would do.

---

## 8. Threshold policy and what the calibration measured

Thresholds and wording were chosen on the **calibration split only** (1,000 tickets,
disjoint from pool and evaluation samples). The evaluation sample was run after the
configuration was frozen. Numbers below are from `calibration_report.txt`.

### Pooling rule

| How a class's texts are combined | agreement, all | agreement, unambiguous |
|---|---|---|
| best text ("max") | 48.2 % | 70.9 % |
| mean of all texts | 47.5 % | 66.7 % |
| **mean of the two best ("top2")** | **48.3 %** | 70.7 % |

"max" and "top2" are equivalent here because every class has exactly the texts it needs;
"top2" was kept because it cannot let a class win merely by having more descriptions.

### The topic margin is informative

| margin between the two best classes | tickets | zero-shot agreement | kNN agreement |
|---|---|---|---|
| below 0.003 | 130 | 26.2 % | 53.1 % |
| 0.003 – 0.005 | 66 | 27.3 % | 48.5 % |
| 0.005 – 0.010 | 185 | 40.5 % | 50.3 % |
| 0.010 – 0.020 | 301 | 52.8 % | 52.5 % |
| 0.020 – 0.030 | 242 | 59.5 % | 57.4 % |
| above 0.030 | 76 | 69.7 % | 67.1 % |

Below a margin of about 0.01 the nearest labelled neighbours are clearly better than the
zero-shot classifier; above it the zero-shot classifier wins. The threshold 0.0075 makes
the second opinion run for 26.2 % of the tickets; it changes 17.9 % and leaves 8.3 %
uncertain. Result: **53.5 % overall and 73.6 % on the unambiguous queues**, against
48.3 % / 70.7 % for zero-shot alone.

### Urgency cannot be validated with this dataset

| Signal | agreement with `priority` | weak High recalled | weak High placed Low |
|---|---|---|---|
| zero-shot descriptions | 35.1 % | 32.8 % | 26.3 % |
| kNN over pool priority (k = 5) | 38.1 % | 53.6 % | 11.7 % |
| fused (the agent) | 41.0 % | 50.3 % | 8.9 % |
| logistic-regression probe trained on the pool | 46.7 % | – | – |
| majority-class baseline | 40.5 % | 0 % | 0 % |

Every signal stays close to the majority baseline; the best supervised probe gains six
points. The synthetic priority labels are barely predictable from the text, so urgency is
designed on the a-priori asymmetric-cost rule and reported with that caveat. The same
probe trained on the mapped queue reaches 56.0 % / 72.0 %, a useful reference for "what a
trained classifier could do with labels".

### Other calibration findings

- **Wording matters more than the rule.** An earlier version of the "Other" class texts
  ("business or investment topics") attracted 218 of 1,000 tickets with 4 % precision; the
  narrow version stays below 6 %.
- **Clarity gate:** 10 words blocks 1.2 % as too short; the vague-similarity adds 1.9 %,
  and only when no topic is recognisable. The first version blocked clear questions
  ("does my policy cover bicycles?") as vague because its "specific" text described a
  problem report; the scenario tests caught it, and "specific" now covers questions too.
- **Safety net:** the data-breach pattern fires on 4.7 % of the calibration tickets, which
  are genuine security-incident reports; "regulator" had only false positives until it was
  narrowed to named authorities.
- **Escalation (calibration):** 19.4 % = 8.1 % uncertain topic + 4.9 % urgent contract
  matter + 4.8 % safety net + 1.6 % out of scope.

### Result on the held-out evaluation sample

The frozen configuration was then run once on the 2,000 evaluation tickets
(`outputs/eval_report.md`): topic agreement 52.8 % (majority baseline 45.2 %), 74.5 % on
the unambiguous queues, 49.2 % for zero-shot alone; urgency 43.2 % (baseline 39.0 %);
2.7 % need more information and 20.1 % are escalated. The numbers are close to the
calibration split (largest difference: urgency, 43.2 % against 41.0 %), so the thresholds
did not overfit it.

---

## 9. Trade-offs

| Trade-off | Choice | Accepted cost |
|---|---|---|
| Latency vs. reasoning | Embeddings only, no LLM | No generated reasoning; template notes and questions |
| Zero-shot vs. supervised | Zero-shot first, kNN as second opinion | Below a trained classifier (56 % vs 53.5 %), but works on day one without labelled insurance data |
| Language coverage | One multilingual model, class texts in EN + DE | Class texts must be maintained twice |
| Escalation rate vs. safety | Lean escalation, but every uncertain topic escalates | ~20 % on this dataset; the levers are listed in the technical document |
| Confidence | Margin between the two best classes | Not a calibrated probability; the margin-agreement table is reported instead |
| Label use | Labels only for the pool and for evaluation | Urgency agreement with `priority` is partly "learning a noisy label" |

---

## 10. Data protection (PII / GDPR)

- The dataset is synthetic and contains no personal data (Section 3), but the design
  assumes real tickets would. Model input is reduced to `subject` + `body`; result files
  store only a 160-character snippet, never the full text. Traces store scores, not text.
- Everything runs locally. No text leaves the machine, which removes the transfer
  question that a cloud LLM would raise (Art. 28 GDPR processor agreement, international
  transfers).
- In production: pseudonymisation before the embedding model (names, e-mail addresses,
  policy numbers, plate numbers), a defined retention for traces, processing on EU
  infrastructure. The embedding model is not trained on customer data.

---

## 11. Decision log

Decisions were confirmed with the candidate before implementation.

| # | Question | Decision | Main reason |
|---|---|---|---|
| 1 | LLM runtime | No LLM, no Ollama | Deterministic, CPU-only, fast; allowed by the assignment |
| 2 | Learning setup | Zero-shot + kNN few-shot second opinion | Better quality with a genuine branching decision; zero-shot-only is reported as ablation |
| 3 | Subset | EN + DE; 250 deliverable, 2,000 evaluation | German is 43 % of the file; HDI is German |
| 4 | Topic model | `multilingual-e5-small`, E5-base as ablation | MIT licence, multilingual, fast on CPU |
| 5 | Missing info | Semantic completeness | No policy numbers exist in the data |
| 6 | Routing | Lean escalation, 6 actions | Escalating every High ticket is not a credible process |
| 7 | Weak labels | Insurance-lens mapping, reported on all and unambiguous queues | Honest about label noise |
| 8 | Toolchain | Plain Python, pinned requirements, no LangChain | Walkable line by line in the interview |
| 9 | Docs | English, PDF via headless Chrome | The assignment and questionnaire are in English |

Refinements made during calibration touch agreed points, so they are listed here to be
challenged (evidence in Section 8): pooling "top2"; `topic_margin` 0.03 → 0.0075 and a
3-of-5 plurality instead of 4-of-5, so that "topic uncertain" escalates about 8 % of the
tickets instead of 59 %; `min_words` 6 → 10; narrow "Other" class texts; safety-net
patterns that ask for incident wording, because the first version matched 8 % of this IT
dataset; language detection leads over channel metadata, because the metadata column is
wrong for 30 % of its "de" rows; the unsupported-language rule comes first and the safety
net before the clarification request; an uncertain topic also receives the question
"Which product or service does your request concern?", so a supervisor can forward it
directly.

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Zero-shot topic classifier confuses Policy with Technical on IT tickets | Second opinion on low margins; wording fixed on calibration only; per-class recall and precision reported |
| Urgency cannot be validated | Stated openly; asymmetric-cost fusion; scenario tests with hand-written urgent and routine tickets |
| Weak labels are noisy, agreement looks low | Majority baseline, unambiguous subset, per-class metrics and macro F1 reported next to every number |
| Dataset has no long, multi-issue or claim tickets | Synthetic scenario tests cover them (`tests/test_scenarios.py`) |
| Notes look mechanical without an LLM | Notes cite the concrete evidence (best class, neighbour votes, rule id) |
| ~20 % escalation on this dataset | Breakdown by rule reported; levers documented (technical document, part F) |
