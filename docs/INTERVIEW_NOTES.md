# Interview notes: likely questions and short answers

Prepared for the technical interview on 8 December 2026. Every answer is backed by
something in the repository; the references point to it.

## 1. Why this model, and not an LLM or a larger embedding model?

`intfloat/multilingual-e5-small` (118M parameters, MIT licence, 100 languages) encodes a
ticket in about 15–20 ms on a CPU (14–21 ms measured, depending on batch size). It is
multilingual, which we need for German and English, and deterministic: same input, same
output. An LLM would give free-text reasoning and better urgency, but costs latency, a
GPU or a slow CPU run, sampling variance and a data protection question. E5-base is

## 2. Why a multi-step workflow and not one prompt or one classifier?

Three reasons. **Different tools are good at different things**: embeddings separate
topics well, but urgency needs a cost-aware rule, and routing is a business rule that a
product owner must be able to read and change. **Conditional steps save work and expose
behaviour**: the kNN second opinion only runs when the topic margin is low, urgency is
skipped for tickets that are blocked anyway, and each decision is visible in the trace.
**Failure isolation**: when a step fails or is unsure, the orchestrator decides what
happens next (ask the customer, escalate to a human) instead of one opaque output.

## 3. How do you know it works without labels?

Four ways, all in the repository. (a) *Weak labels*: queue → topic and priority →
urgency under a documented mapping, reported with majority baselines, per-class recall
and precision, macro F1, and separately on the four unambiguous queues
(`outputs/eval_report.md`). (b) *Calibration/evaluation separation*: all thresholds were
fixed on 1,000 calibration tickets; the 2,000 evaluation tickets were run once afterwards.
(c) *Scenario tests* with hand-written tickets for the cases the dataset lacks: very
short, long multi-issue, spam, out of scope, foreign language, a claim, suspected fraud
(`tests/test_scenarios.py`). (d) *Unit tests* with a deterministic fake embedder for every
branch of the orchestrator (42 tests).

## 4. What does a missed urgent ticket cost, and what did you do about it?

More than a false alarm: regulatory deadlines, customer harm, churn. So the urgency
fusion is biased upwards. If the zero-shot descriptions and the labelled neighbours
disagree, the higher level wins; tickets with a safety-net signal (fraud, legal,
regulator, data breach, formal complaint) always go to a supervisor; an urgent claim
goes to a supervisor instead of straight into the claims queue. The price is that about
44 % of the tickets come out as High on this dataset. The number to watch in production
is "weak High placed Low" (8.9 % on the calibration split, 8.1 % on the 2,000 evaluation
tickets), because that is the expensive mistake.

## 5. Why is urgency agreement barely above the baseline?

Because the dataset's `priority` column is barely predictable from the text. The evidence:
a logistic-regression probe trained on 2,000 labelled tickets reaches 46.7 % against a
40.5 % majority baseline; kNN and zero-shot descriptions land between 35 % and 40 %
(`docs/calibration_report.txt`). The synthetic priorities do not follow from the wording.
I therefore designed urgency on the a-priori cost rule and report it with that caveat.
With real HDI labels I would train a small classifier and measure properly.

## 6. Why is topic agreement "only" about 53 %?

Three parts of it are label noise: the queue is not an insurance topic. "Returns and
Exchanges" contains no claims at all, so Claims recall is almost zero by construction
(4 % on the evaluation tickets); "Customer Service" and "Product Support" contain
technical incidents that the classifier, rightly, calls Technical. On the four
unambiguous queues the agent reaches about 74 %; a constant "Technical" classifier would
reach 82 % there but never finds a Billing ticket, which is why I report per-class recall
and macro F1 next to it. The fusion with the kNN second opinion adds about four points
over zero-shot alone (52.8 % vs 49.2 %), and a trained classifier would add more (on the
calibration split a logistic-regression probe reaches 56 % overall, 72 % unambiguous).

## 7. What did the calibration change?

It turned a non-working first draft into the frozen configuration. The provisional
threshold (margin 0.03, 4 of 5 neighbours) left 59 % of the tickets "uncertain" and
escalated 65 % of them. The margin-versus-accuracy table showed that the neighbours are
only better than zero-shot below a margin of about 0.01, so the threshold became 0.0075
with a 3-of-5 plurality: second opinion for 26 %, 8 % uncertain, escalation 19 % on the
the calibration tickets. The same pass fixed the pooling rule, narrowed the "Other" class
texts (they attracted 22 % of tickets with 4 % precision), raised the clarity threshold
to 10 words, and tightened the safety-net patterns.

## 8. How would you take this to production at HDI?

Wrap the agent behind a small API (container on ECS Fargate or Lambda in `eu-central-1`),
fed by the ticket system through an SQS queue; write results to S3/DynamoDB with the
trace for audit; pseudo­nymise names, e-mail addresses and policy numbers before
embedding; run in shadow mode next to human triage for two weeks and compare; then
automate only the high-confidence routes (FAQ, billing, technical) and keep humans for
everything uncertain or escalated. Override data from the agents becomes the label set for
a trained classifier and for quarterly re-evaluation.

## 9. What about data protection?

Nothing leaves the process: embeddings run locally, no generative model, no SaaS. Result
files store a 160-character snippet, traces store scores instead of text, and the kNN pool
holds only ticket texts that stay inside the same environment. The dataset itself is
synthetic and contains no personal data, but the design assumes real tickets would.

## 10. Walk me through one ticket.

Take R00322 from `outputs/triage_results.json`: "Ongoing Problem with Evernote
Synchronization", 97 words. Language: English, detected with confidence 1.00. Topic:
Technical/Online Access with a margin of 0.036 over Claims/Damage, above the threshold,
so the second opinion is *skipped* (the trace says so). Clarity gate: 97 words, similarity
to "specific" (0.792) higher than to "vague" (0.787), passed. Urgency: descriptions and 3
of 5 neighbours say Medium → Medium. Reference slots: no error message, date or policy
number → three templated questions. Safety net: no signal. Routing rule R8b: forward to
technical support. Every one of these steps is a line in the `trace` list.

## 11. Why are Claims almost never predicted, and "Other" rarely?

The dataset contains practically no damage claims: "Returns and Exchanges" is the only
queue mapped to Claims, and its tickets are ordinary IT issues (that is why Claims recall
is only 4 % on the evaluation tickets, and I say so). The scenario tests prove the class itself works: a storm-damage
ticket is classified as Claims/Damage. "Other" is rare because only 3.4 % of the tickets
carry an out-of-scope weak label, and the class texts were deliberately kept narrow.

## 12. Why kNN and not a trained classifier for the second opinion?

kNN needs no training step, is exact for 2,000 neighbours, and its evidence is readable
("3 of the 5 nearest labelled tickets say Policy"). It is also easy to maintain: refresh
the pool and the behaviour follows. With real labels a logistic regression on the same
embeddings is better (56 % vs 54 % on calibration), so I would switch once enough
labelled tickets exist.

## 13. How reproducible is it?

Fixed seed for the splits, pinned dataset version, pinned library versions
(`requirements.txt`), deterministic CPU inference, `temperature` is not applicable
because nothing is sampled. A checkpoint written with a different configuration is
refused on resume, and `run_meta.json` records configuration, versions and timing per
run.

## 14. What are the weaknesses of the weak-label mapping?

"Returns and Exchanges → Claims" is noise; "Product Support / Customer Service /
Sales → Policy/Contract" is an interpretation; even the unambiguous queues are lopsided
(82 % technical). That is why every agreement number sits next to its majority baseline
and why the per-class view matters more than the single percentage.

## 15. How do you handle a ticket with several issues?

The embedding of the whole ticket is dominated by its most prominent issue, so the agent
picks that topic and attaches up to three clarification questions. It cannot split the
ticket into sub-issues; that is one of the first things an LLM step would add
(technical document F). The long multi-issue scenario in `tests/test_scenarios.py`
checks that such a ticket is triaged and not blocked.

## 16. What would you do with two more weeks?

Real labels from HDI agents on a stratified sample (300–500 tickets) and a trained
classifier on top of the embeddings; an LLM step for urgency, missing information and
free-text notes behind the same interface, evaluated side by side; retrieval of the real
FAQ article instead of a placeholder key; multi-issue splitting; AWS deployment with
queue, API, monitoring dashboards, drift alerts and a human-in-the-loop review screen.

## 17. What did your own tests find?

A design flaw the dataset could not show. The scenario tests sent a simple coverage
question ("does my household insurance cover bicycles against theft?") and a question
about the office cafeteria; the clarity gate blocked both as "vague". The reason: the
"specific" description was written as a *detailed problem report*, so a clear question
did not resemble it. On the dataset this was invisible, because its tickets are problem
reports and the blocked rate looked reasonable (1–3 %). In a real insurance inbox, full
of simple questions, it would have produced many wrong "needs more information" results.
The fix: the gate now blocks on vagueness only when no topic is recognisable either, and
"specific" covers questions as well as problems. The lesson I take from it: aggregate
rates on one dataset can hide semantic errors, so hand-written edge cases belong in the
test suite.

## 18. Have you built something like this before?

Yes, and it is public. `laya-triage` (github.com/Gjusev/laya-triage) is multilingual
support-ticket triage on a local System 1 decision model (`laya`, Apache-2.0): a coarse
pass routes 77 banking intents into 12 clusters and scores urgency, frustration, churn and
refund signals in the same forward pass; a fine pass picks the intent inside the winning
cluster; anything below a routing confidence of 0.84 goes to a human. Zero-shot it reached
51 % hierarchical intent accuracy; after fine-tuning on about 10,000 labelled tickets,
90.5 %, with a measured escalation curve (75 % accuracy at 60 % coverage, zero-shot). Two
lessons from it went straight into this take-home: signal confidence (urgency) must not
gate escalation, because score-type signals are structurally less confident and would hand
off nearly everything; and results belong in a coverage-versus-accuracy view, not in a
single percentage. This take-home is deliberately the no-labels variant, embeddings and a
kNN second opinion instead of a fine-tuned decision model, because the assignment forbids
labelling the data.

Other repositories worth pointing to when the question fits:

- **`laya-evals`** (calibration audit: ECE, Brier, reliability bins, coverage/accuracy
  curve, threshold advisor) and **`gate-calibrated`** (an act/ask gate for tool-using
  agents with a threshold from conformal risk control, evaluated on tau-bench): how I
  would turn the topic margin into a calibrated probability and choose the escalation
  threshold from a target error rate.
- **`nexary-platform`** (on-premise enterprise AI platform with audit events and SYSLOG
  export, deployed inside customer networks): the deployment pattern I would propose for a
  regulated insurer, next to the AWS variant in the technical document.
- **`datenmaske-skills`** (German PII detection and redaction, DSGVO checklist): the
  pseudonymisation step before embedding in production.
