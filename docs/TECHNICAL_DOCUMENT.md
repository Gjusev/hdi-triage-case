# Technical Document: Insurance Support Ticket Triage Agent

Take-home assignment, *AI Engineer – Schwerpunkt Automatisierung*. Companion files:
`README.md` (setup and usage), `docs/ANALYSIS.md` (decisions and evidence) and
`outputs/eval_report.md` (all evaluation tables).

## A. Problem understanding

**Interpretation.** An insurer's shared inbox receives tickets of very different kinds.
Today a human reads each one and decides what it is about, how urgent it is and who
should act. The agent automates exactly this first decision and nothing else: it does
not answer the customer and does not decide a claim. For every ticket it returns topic,
urgency, next action, clarification questions if information is missing, and a short
explanation with a trace of every step. The guiding principle is *assist, decide safely*:
a wrong automation costs more than no automation, so everything the agent is unsure
about goes to a human.

**Treating IT tickets as insurance tickets.** The dataset contains business-to-business
IT tickets; the assignment asks to treat them as insurance tickets. I applied that at
the content level: the classifier reads only the customer's words and maps them to the
five insurance topics through insurance-worded class descriptions. The dataset's `queue`
column is never shown to the classifier and serves afterwards only as a weak reference.
The line between the two large classes follows the same reading: *Policy/Contract* is
asking about or changing the product; *Technical/Online Access* is something that does
not work.

**Assumptions.** *Topics:* Policy/Contract (coverage, terms, contract changes, product
questions, feature requests); Claims/Damage (damage, loss, compensation, claim status);
Billing/Payment (invoices, debits, prices, payment methods); Technical/Online Access
(login, portal, app, errors, outages, security incidents); Other (outside insurance
service). *Urgency* measures the cost of waiting one more day: High when a customer is
blocked or money, data, health or a legal position is at risk; Medium for a real problem
with a workaround; Low for information, feedback and routine changes. *Processes* behind
the actions: a knowledge-base team, a billing team, a technical team, claims handlers,
supervisors for sensitive or unclear cases, and a "request information" step. Because a
missed urgent ticket costs far more than escalating a non-urgent one, disagreements
between urgency signals resolve upwards.

## B. Data and preprocessing

**Which data, and why.** Of the five CSV files I use only
`aa_dataset-tickets-multi-lang-5-2-50-version.csv` (dataset version 14, 28,587 rows): it
is the current and richest file and the only one that mixes English and German (16,338
EN, 12,249 DE). The `german_normalized` files use a different taxonomy (43 industry
queues, five priority levels) and do not overlap. Both languages are used: German is
43 % of the file and 40–44 % of every queue, HDI is a German insurer and the embedding
model is multilingual.

| Observation (measured with `scripts/inspect_dataset.py`) | Consequence |
|---|---|
| No ticket ID column | surrogate ID = row number of the pinned file, plus a text hash |
| 13.4 % empty subjects; median 54 words per body, maximum 175 | subject + body as input; the dataset has no long tickets, so a scenario test covers them |
| 0 policy, contract or order numbers | "no policy number" cannot block triage (see D) |
| Queue labels are noisy ("Returns and Exchanges" contains no claims) | weak labels only, always reported with baselines |
| `priority` is barely predictable from text (best supervised probe 46.7 % vs 40.5 % majority) | urgency cannot be validated with this dataset |
| 128 of 428 "de" tickets on the calibration split are written in English | the language detector decides; the column is only a fallback |

**Fields.** Model input is the cleaned `subject` and `body`. `answer` (the agent's
resolution) would leak the outcome and is excluded; `type` and `tags` are not used.
`queue` and `priority` serve as weak labels in the evaluation and as labels for the kNN
pool; they never reach the classifier.

**Splits** (all disjoint, seed 42, stratified by language × queue): deliverable 250
tickets (the required output file), evaluation 2,000 (contains the 250), few-shot pool
2,000 (stratified by priority), calibration 1,000 for thresholds and wording.

**Preprocessing.** Unescape `\n`, remove `<br>` and HTML tags, collapse whitespace,
trim; combine subject and body; cut at 512 tokens (the model limit); detect the language
with lingua n-gram models. Heavy NLP cleaning is deliberately absent: the embedding model
was trained on natural text.

## C. Architecture and tools

```
main.py ─► orchestrator (triage/agent.py) ─► TriageResult (Pydantic) ─► CSV / JSON
              1 language          lingua             5 urgency         E5 + kNN
              2 topic (zero-shot) E5-small           6 reference slots regex
              3 clarity gate      E5 + word count    7 safety net      keywords
              4 second opinion    kNN, conditional   8 routing         if/else table
```

| Component | Choice | Why |
|---|---|---|
| Embeddings | `intfloat/multilingual-e5-small` via sentence-transformers | MIT licence, 100 languages, about 15–20 ms per ticket on a CPU, deterministic; E5-base is reported as ablation |
| Topic | zero-shot: cosine similarity to four insurance-worded class texts per language; class score = mean of its two best texts | works without labelled insurance data; every decision can be traced to a written text; best of three pooling rules on the calibration split |
| Second opinion | kNN (k = 5) over 2,000 labelled pool tickets | exact, readable evidence ("3 of 5 nearest tickets"), no training step |
| Urgency | zero-shot urgency texts fused with a kNN vote over past priorities | combines an a-priori cost rule with "how similar tickets were handled" |
| Clarity gate | similarity to "specific" versus "vague" texts, plus a word count | model-based check for tickets without an identifiable request |
| Language, schemas | lingua; Pydantic, one model per step | accurate on short texts; a malformed intermediate result cannot travel unnoticed |
| Orchestration | plain Python, no framework | every line stays readable; a framework adds nothing for eight steps |

**Alternatives considered.** A local decision model such as `laya` (Apache-2.0) returns
a typed choice with a calibrated confidence in about 100 languages, but it needs one to
three seconds per ticket on a CPU and reaches its full quality only after fine-tuning
(51 % → 90.5 % intent accuracy in my open-source project `laya-triage`, the same task on
banking tickets). For 2,000 unlabelled tickets on a CPU, embeddings at about 20 ms per
ticket were the better trade-off; `laya` is the first upgrade once labels exist (see F).

**Orchestration.** The orchestrator owns the order and the conditions. The second
opinion only runs when the topic margin is below 0.0075 and the ticket is actionable;
urgency is not assessed for a ticket blocked at the clarity gate (it gets the neutral
Medium); every step, including a skipped one, is written to the trace with its reason.

## D. Agentic workflow and behavior

**Decision logic.** (1) Detect the language. (2) Compute the zero-shot topic. (3) Clarity
gate: fewer than 10 words blocks; a text that reads as vague blocks only if no topic is
recognisable either. (4) On a low margin, ask the five nearest labelled tickets: a
3-of-5 plurality replaces the topic, otherwise the topic is marked *uncertain*.
(5) Urgency: the same label from both signals is kept; one confident signal wins;
otherwise the higher level. (6) Missing policy reference, date or error message become up
to three templated questions in the ticket's language. (7) Safety net: fraud, legal,
regulator, data breach, formal complaint. (8) Routing, checked top to bottom:

| Rule | Condition | Next action |
|---|---|---|
| R1 | language detected, but no templates for it | escalate to human supervisor |
| R2 | safety-net signal | escalate to human supervisor |
| R3 | needs more information | request more information |
| R4 | language undetermined on a usable text | escalate to human supervisor |
| R5 | topic uncertain after the second opinion | escalate to human supervisor |
| R6 | Claims/Damage | High → escalate; otherwise create or update claim |
| R7 | Billing/Payment | Low → FAQ/self-service; otherwise forward to billing |
| R8 | Technical/Online Access | Low → FAQ/self-service; otherwise forward to technical support |
| R9 | Policy/Contract | Low/Medium → FAQ/self-service; High → escalate |
| R10 | Other | Low → FAQ/self-service; Medium/High → escalate |

**Missing or unclear information.** The assignment names a missing policy number as an
example. Not one ticket of this dataset contains a policy number, so applied literally
the rule would flag every ticket. I therefore read "needs more information" as *semantic
completeness*: triage is blocked only when the text contains no identifiable problem or
request ("help!!", a one-word message, a text nobody can make sense of). The customer
then receives a request for details in their own language. A missing policy number is
not ignored: it becomes a non-blocking question attached to an otherwise actionable
ticket, which is what a human agent does. A ticket whose topic stays uncertain goes to a
supervisor together with the question "Which product or service does your request
concern?".

**ML and LLM methods versus rules.**

| Step | Technique | Models or rules |
|---|---|---|
| Language, topic, second opinion, urgency, clarity | embeddings, kNN, n-gram language models | models |
| Reference slots, safety net | regular expressions | rules (complement) |
| Routing | if/else table | rules, deliberately: a business rule that must stay auditable |
| Notes, questions | templates filled from the signals | rules, no generative model |

**Calibration.** Thresholds and class texts were fixed on the 1,000 calibration tickets;
the evaluation tickets were run once, afterwards. Calibration changed four things. The
provisional margin threshold (0.03) and neighbour agreement (4 of 5) left 59 % of the
tickets uncertain and escalated 65 % of them; 0.0075 with 3 of 5 gives about 27 % second
opinions, 8 % uncertain and 20 % escalation on the evaluation tickets. The "Other" class
texts had to be narrowed (they attracted 22 % of the tickets with 4 % precision). And the
clarity gate had to learn that a clear question is specific: the first version blocked
"does my household insurance cover bicycles?", which the scenario tests exposed.

## E. End-to-end testing and evaluation

**Unit tests (42, about two seconds).** A deterministic fake embedder (one marker word
per class) drives every branch of the orchestrator without a model: normal ticket, very
short ticket, vague ticket, adopted and rejected second opinion, every urgency fusion
rule, safety net, unsupported language, German questions, reference slots, the routing
table and the data splits.

**Scenario tests with the real model (10).**

| Scenario | Expected | Result |
|---|---|---|
| Normal English ticket (cannot log in, error 403) | Technical, forwarded, not blocked | as expected |
| Normal German ticket (charged twice) | Billing, German questions | as expected |
| Very short ticket "help!!" | request more information, Medium | as expected |
| Long ticket with three issues (167 words) | triaged, not blocked, at most 3 questions | as expected |
| Spam ("free iPhone") | Other, escalated | as expected |
| Out-of-scope request (cafeteria) | Other | as expected (the first version blocked it) |
| Spanish ticket | escalated, rule R1 | as expected |
| Storm damage | Claims/Damage | as expected |
| Suspected fraud | escalated, rule R2 | as expected |
| Simple coverage question | Policy/Contract, FAQ | as expected (the first version blocked it) |

**Weak-label evaluation on 2,000 held-out tickets** (queue → topic, priority → urgency;
all tables in `outputs/eval_report.md`). Both runs used the frozen configuration. E5-base
is an ablation whose thresholds were not recalibrated, so the comparison mainly shows
that the pipeline does not depend on the embedding size.

| Measurement | E5-small (delivered) | E5-base |
|---|---|---|
| Topic agreement, all tickets (majority baseline 45.2 %) | **52.8 %** (95 % CI 50.6–55.0) | 52.5 % |
| Topic agreement, zero-shot only | 49.2 % | 50.8 % |
| Topic agreement, unambiguous queues (n = 1,101) | **74.5 %** (71.8–77.0) | 70.7 % |
| Topic macro F1 (baseline 0.12) | 0.36 | 0.34 |
| Billing: precision / recall | 73 % / 56 % | 87 % / 44 % |
| Technical: precision / recall | 55 % / 79 % | 54 % / 76 % |
| Second opinion consulted / changed the topic / left uncertain | 27.5 % / 19.4 % / 8.2 % | 16.7 % / 11.2 % / 5.5 % |
| Urgency agreement (baseline 39.0 %) | 43.2 % (95 % CI 41.0–45.4) | 43.6 % |
| Weak High recalled as High / placed Low | 54.7 % / 8.1 % | 52.8 % / 4.2 % |
| Needs more information / escalated | 2.7 % / 20.1 % | 7.0 % / 18.6 % |
| ms per ticket (pool indexing 29 s / 104 s) | 16 | 54 |

The topic margin is informative: auto-routing only tickets with a margin of at least
0.02 would cover 32 % of the tickets at 93 % agreement on the unambiguous queues (at
least 0.03: 9 % coverage at 98 %), so the escalation threshold can be chosen from a
target error rate.

**How to read these numbers.** The dataset's queue is not an insurance topic and its
labels are noisy, so agreement is a plausibility signal, not an accuracy. Three facts
matter more than the headline number. On the unambiguous queues the agent reaches
74.5 %, where a constant "Technical" classifier would reach 82 % but never find a
Billing ticket (the agent finds it with 73 % precision and 56 % recall). Claims recall is
4 % because the dataset contains no claims; the scenario tests show that the class
itself works. And urgency stays near the majority baseline because `priority` itself is
barely predictable from the text. English and German tickets agree with their labels at
the same rate (53.9 % and 51.3 %).

**Metrics to monitor in production.** *Quality:* override rate of the human agents per
topic and per action (the real accuracy), urgent tickets downgraded (the expensive
mistake), share of escalations and of "needs more information". *Drift:* distributions of
topics, actions, languages and topic margins against a reference window; mean margin;
freshness of the labelled pool. *Operations:* latency per ticket, failure rate, model and
pool versions. *Business:* share of tickets handled without a human, time to first
response for High tickets, reply rate to clarification requests. Alerts on sudden shifts
(for example an escalation rate five points above the previous week) and a monthly
review of a random sample with the team.

## F. Limitations and improvements

**Limitations.** *Technical:* embeddings only, so there is no free-text reasoning; notes
and questions are templates; a ticket with several issues is routed by its dominant
issue only. *Data:* the tickets are synthetic IT tickets, not insurance tickets; there
are no damage claims, so the most insurance-specific class cannot be evaluated on real
data; queue and priority labels are noisy; about 30 % of the "German" rows are English
text. *Quality:* topic agreement is limited by the labels rather than by the classifier
on the interpretive queues; urgency cannot be validated; about 20 % of the tickets are
escalated on this dataset, 8 % of them because the topic stays uncertain.

**With two more weeks.** (1) *Labels and fine-tuning:* have HDI agents label 300–500
stratified real tickets and measure the real accuracy. A logistic regression on the same
embeddings already matches the agent on the calibration split (56 % vs 54 %), and
fine-tuning goes further: in my open-source project `laya-triage`, fine-tuning the local
decision model `laya` on about 10,000 labelled banking tickets raised intent accuracy
from 51 % to 90.5 %, the path I would propose as soon as real labels exist. (2) *LLM
step:* add a local LLM behind the same tool interface for urgency, missing information
and free-text notes, evaluated side by side with the embedding version. (3) *Knowledge
base:* retrieve the real FAQ article instead of a placeholder key; split multi-issue
tickets. (4) *AWS deployment:* a container on ECS Fargate behind an API Gateway, fed by
SQS from the ticket system, results to S3 with the trace for audit, all in
`eu-central-1`; pseudonymisation before embedding (I keep an open-source DSGVO skill for
German PII redaction, `datenmaske-skills`), encryption at rest, IAM least privilege,
retention rules for traces. The same container runs on premises, which matters for an
insurer that may not want tickets in a public cloud; I operate a comparable
audit-logged on-premise AI platform (`nexary-platform`). (5) *Monitoring and feedback:*
CloudWatch dashboards for the metrics above, drift alarms, a review screen where agents
confirm or override the suggestion; the overrides become the labels of the next model
version. (6) *Calibrated confidence:* turn the topic margin into a probability with a
calibration audit (reliability bins, ECE, coverage/accuracy curve, as in my open-source
tool `laya-evals`), so that the escalation threshold follows from a target error rate.
(7) *Rollout:* two weeks in shadow mode next to human triage, then automate only the
high-confidence routes.
