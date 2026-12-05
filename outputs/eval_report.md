# Evaluation report: triage results versus weak labels

The dataset is an IT support dataset. Its `queue` and `priority` columns serve as **weak
labels** through an explicit, documented mapping that was never shown to the classifier
(queue -> insurance topic, priority -> urgency). The labels are noisy and the mapping is
partly interpretive, so every number is a **plausibility signal, not an accuracy against
ground truth**. Four queues are unambiguous (Technical Support, IT Support, Service
Outages and Maintenance, Billing and Payments); they are reported separately. Intervals
are 95 % Wilson intervals. The majority-class baseline shows what a classifier that
always predicts the most frequent label would achieve.

## Runs compared

| run | model | tickets | topic agreement | topic, unambiguous queues | topic macro F1 | urgency agreement | weak High recalled | weak High placed Low | needs info | escalated | ms / ticket |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e5-small` | `intfloat/multilingual-e5-small` | 2000 | 52.8% (50.6% – 55.0%) | 74.5% (n = 1101) | 0.36 | 43.2% (41.0% – 45.4%) | 54.7% | 8.1% | 2.7% | 20.1% | 16 |
| `e5-base` | `intfloat/multilingual-e5-base` | 2000 | 52.5% (50.4% – 54.7%) | 70.7% (n = 1101) | 0.34 | 43.6% (41.5% – 45.8%) | 52.8% | 4.2% | 7.0% | 18.6% | 54 |

## Run `e5-small`

Model `intfloat/multilingual-e5-small`, 2000 tickets (613 written in German), 6.8 s model load, 29.0 s pool indexing, 16 ms per ticket.

### Topic versus the mapped queue

| classifier | n | agreement | 95 % interval | kappa | macro F1 |
|---|---|---|---|---|---|
| final (zero-shot + second opinion) | 2000 | 52.8% | 50.6% – 55.0% | 0.23 | 0.36 |
| zero-shot only | 2000 | 49.2% | 47.0% – 51.4% | 0.19 | 0.32 |
| unambiguous queues only | 1101 | 74.5% | 71.8% – 77.0% | 0.39 | 0.31 |
| English tickets | 1143 | 53.9% | - | 0.26 | 0.37 |
| German tickets | 857 | 51.3% | - | 0.20 | 0.33 |
| **majority-class baseline** | 2000 | 45.2% | 43.1% – 47.4% | - | 0.12 |
| **majority baseline on unambiguous queues** | 1101 | 82.2% | 79.8% – 84.3% | - | 0.18 |

Per class, final topic:

| class | precision | recall | F1 | weak support |
|---|---|---|---|---|
| Policy/Contract | 47.5% | 31.2% | 0.38 | 730 |
| Claims/Damage | 23.5% | 4.0% | 0.07 | 100 |
| Billing/Payment | 73.3% | 56.1% | 0.64 | 196 |
| Technical/Online Access | 55.4% | 78.5% | 0.65 | 905 |
| Other | 5.6% | 5.8% | 0.06 | 69 |

| weak label \ predicted | Policy/Contract | Claims/Damage | Billing/Payment | Technical/Online Access | Other | n | recall |
|---|---|---|---|---|---|---|---|
| **Policy/Contract** | 228 | 6 | 28 | 437 | 31 | 730 | 31.2% |
| **Claims/Damage** | 32 | 4 | 5 | 48 | 11 | 100 | 4.0% |
| **Billing/Payment** | 30 | 2 | 110 | 46 | 8 | 196 | 56.1% |
| **Technical/Online Access** | 166 | 5 | 6 | 710 | 18 | 905 | 78.5% |
| **Other** | 24 | 0 | 1 | 40 | 4 | 69 | 5.8% |
| *precision* | 47.5% | 23.5% | 73.3% | 55.4% | 5.6% |  |  |

Second opinion: consulted for 27.5% of the tickets, changed the topic in 19.4%, left 8.2% uncertain.

### Urgency versus the dataset priority

| signal | n | agreement | 95 % interval | kappa | macro F1 | weak High recalled | weak High placed Low |
|---|---|---|---|---|---|---|---|
| fused (final) | 2000 | 43.2% | 41.0% – 45.4% | 0.10 | 0.38 | 54.7% | 8.1% |
| zero-shot only | 1946 | 37.1% | 35.0% – 39.3% | 0.06 | 0.37 | 36.1% | 29.9% |
| kNN only | 1946 | 42.5% | 40.3% – 44.7% | 0.10 | 0.39 | 50.5% | 9.0% |
| **majority-class baseline** | 2000 | 39.0% | 36.9% – 41.2% | - | 0.19 | - | - |

| weak label \ predicted | Low | Medium | High | n | recall |
|---|---|---|---|---|---|
| **Low** | 66 | 220 | 175 | 461 | 14.3% |
| **Medium** | 92 | 371 | 296 | 759 | 48.9% |
| **High** | 63 | 290 | 427 | 780 | 54.7% |
| *precision* | 29.9% | 42.1% | 47.6% |  |  |

Urgency was not assessed for 54 tickets blocked at the clarity gate; they carry Medium.

### Is the topic margin informative?

| margin | tickets | agreement (zero-shot) | agreement (final) |
|---|---|---|---|
| 0.000 – 0.005 | 405 | 35.1% | 47.2% |
| 0.005 – 0.010 | 365 | 37.3% | 43.6% |
| 0.010 – 0.020 | 588 | 49.8% | 49.8% |
| 0.020 – 0.030 | 465 | 60.9% | 60.9% |
| 0.030 – 1.000 | 177 | 73.4% | 73.4% |

### Selective routing: agreement if only confident tickets were automated

| auto-route tickets with topic margin ≥ | coverage | agreement among them (all / unambiguous queues) |
|---|---|---|
| 0.000 | 100.0% | 52.8% / 74.5% |
| 0.005 | 79.8% | 54.2% / 79.0% |
| 0.010 | 61.5% | 57.4% / 85.0% |
| 0.020 | 32.1% | 64.3% / 93.0% |
| 0.030 | 8.8% | 73.4% / 97.7% |

### Behaviour of the agent

| signal | value |
|---|---|
| next action | forward_to_technical_support 52.8%, escalate_to_human_supervisor 20.1%, faq_self_service 18.6%, forward_to_billing 5.5%, request_more_information 2.6%, create_or_update_claim 0.4% |
| escalated to a supervisor | 20.1% |
| FAQ / self-service | 18.6% |
| needs more information | 2.7% |
| routing rules | R8b 52.8%, R9b 15.3%, R5 8.0%, R7b 5.5%, R9a 5.2%, R2 5.1%, R3 2.6%, R8a 2.2%, R10b 1.6%, R7a 0.8%, R6b 0.4%, R10a 0.2%, R6a 0.2%, R1 0.1% |
| urgency fusion rules | knn_confident_zero_shot_unsure 36.4%, agree_low_confidence 30.2%, both_unsure_higher_wins 12.7%, disagreement_higher_wins 10.6%, both_agree 3.9%, zero_shot_confident_knn_split 3.5%, not_assessed 2.7% |
| safety net matched | 5.1% |
| detected language differs from the dataset column | 12.2% |
| clarification questions per ticket | 2.29 |

## Run `e5-base`

Model `intfloat/multilingual-e5-base`, 2000 tickets (613 written in German), 9.1 s model load, 103.7 s pool indexing, 54 ms per ticket.

### Topic versus the mapped queue

| classifier | n | agreement | 95 % interval | kappa | macro F1 |
|---|---|---|---|---|---|
| final (zero-shot + second opinion) | 2000 | 52.5% | 50.4% – 54.7% | 0.21 | 0.34 |
| zero-shot only | 2000 | 50.8% | 48.6% – 53.0% | 0.19 | 0.33 |
| unambiguous queues only | 1101 | 70.7% | 67.9% – 73.3% | 0.31 | 0.29 |
| English tickets | 1143 | 53.5% | - | 0.24 | 0.36 |
| German tickets | 857 | 51.3% | - | 0.18 | 0.31 |
| **majority-class baseline** | 2000 | 45.2% | 43.1% – 47.4% | - | 0.12 |
| **majority baseline on unambiguous queues** | 1101 | 82.2% | 79.8% – 84.3% | - | 0.18 |

Per class, final topic:

| class | precision | recall | F1 | weak support |
|---|---|---|---|---|
| Policy/Contract | 47.9% | 36.7% | 0.42 | 730 |
| Claims/Damage | 33.3% | 1.0% | 0.02 | 100 |
| Billing/Payment | 87.0% | 44.4% | 0.59 | 196 |
| Technical/Online Access | 53.9% | 76.4% | 0.63 | 905 |
| Other | 7.0% | 5.8% | 0.06 | 69 |

| weak label \ predicted | Policy/Contract | Claims/Damage | Billing/Payment | Technical/Online Access | Other | n | recall |
|---|---|---|---|---|---|---|---|
| **Policy/Contract** | 268 | 0 | 6 | 432 | 24 | 730 | 36.7% |
| **Claims/Damage** | 31 | 1 | 1 | 59 | 8 | 100 | 1.0% |
| **Billing/Payment** | 41 | 1 | 87 | 60 | 7 | 196 | 44.4% |
| **Technical/Online Access** | 194 | 1 | 5 | 691 | 14 | 905 | 76.4% |
| **Other** | 25 | 0 | 1 | 39 | 4 | 69 | 5.8% |
| *precision* | 47.9% | 33.3% | 87.0% | 53.9% | 7.0% |  |  |

Second opinion: consulted for 16.7% of the tickets, changed the topic in 11.2%, left 5.5% uncertain.

### Urgency versus the dataset priority

| signal | n | agreement | 95 % interval | kappa | macro F1 | weak High recalled | weak High placed Low |
|---|---|---|---|---|---|---|---|
| fused (final) | 2000 | 43.6% | 41.5% – 45.8% | 0.10 | 0.38 | 52.8% | 4.2% |
| zero-shot only | 1860 | 37.7% | 35.6% – 40.0% | 0.06 | 0.37 | 35.6% | 24.9% |
| kNN only | 1860 | 42.2% | 40.0% – 44.5% | 0.09 | 0.38 | 51.5% | 8.0% |
| **majority-class baseline** | 2000 | 39.0% | 36.9% – 41.2% | - | 0.19 | - | - |

| weak label \ predicted | Low | Medium | High | n | recall |
|---|---|---|---|---|---|
| **Low** | 50 | 251 | 160 | 461 | 10.8% |
| **Medium** | 63 | 411 | 285 | 759 | 54.2% |
| **High** | 33 | 335 | 412 | 780 | 52.8% |
| *precision* | 34.2% | 41.2% | 48.1% |  |  |

Urgency was not assessed for 140 tickets blocked at the clarity gate; they carry Medium.

### Is the topic margin informative?

| margin | tickets | agreement (zero-shot) | agreement (final) |
|---|---|---|---|
| 0.000 – 0.005 | 305 | 41.3% | 47.2% |
| 0.005 – 0.010 | 305 | 38.0% | 43.6% |
| 0.010 – 0.020 | 573 | 48.0% | 48.0% |
| 0.020 – 0.030 | 505 | 60.8% | 60.8% |
| 0.030 – 1.000 | 312 | 61.5% | 61.5% |

### Selective routing: agreement if only confident tickets were automated

| auto-route tickets with topic margin ≥ | coverage | agreement among them (all / unambiguous queues) |
|---|---|---|
| 0.000 | 100.0% | 52.5% / 70.7% |
| 0.005 | 84.8% | 53.5% / 75.4% |
| 0.010 | 69.5% | 55.7% / 82.3% |
| 0.020 | 40.8% | 61.1% / 92.0% |
| 0.030 | 15.6% | 61.5% / 92.3% |

### Behaviour of the agent

| signal | value |
|---|---|
| next action | forward_to_technical_support 52.8%, escalate_to_human_supervisor 18.6%, faq_self_service 18.4%, request_more_information 6.9%, forward_to_billing 3.4% |
| escalated to a supervisor | 18.6% |
| FAQ / self-service | 18.4% |
| needs more information | 7.0% |
| routing rules | R8b 52.8%, R9b 15.5%, R9a 7.0%, R3 6.9%, R5 5.4%, R2 5.1%, R7b 3.4%, R8a 2.1%, R10b 1.1%, R7a 0.6%, R10a 0.1%, R1 0.1% |
| urgency fusion rules | knn_confident_zero_shot_unsure 35.0%, agree_low_confidence 27.2%, both_unsure_higher_wins 12.3%, disagreement_higher_wins 9.6%, not_assessed 7.0%, both_agree 5.1%, zero_shot_confident_knn_split 3.8% |
| safety net matched | 5.1% |
| detected language differs from the dataset column | 12.2% |
| clarification questions per ticket | 2.27 |

