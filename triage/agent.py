"""The orchestrator: decides which steps run for a ticket, records why, assembles the result.

This is the "agent" of the assignment. It owns no classification logic itself. It calls
the tools in order, skips steps that cannot answer anything, and writes a trace for every
ticket so the decision can be audited (docs/ANALYSIS.md, Section 7).

    1 language          always
    2 topic             always (zero-shot); its margin is an input of the gate
    3 clarity gate      always; blocks tickets without an identifiable problem
    4 second opinion    only if the topic margin is low and the ticket is not blocked
    5 urgency           skipped for blocked tickets (no problem text to judge)
    6 reference slots   templated questions, never blocking
    7 safety net        always
    8 routing           deterministic table
"""

import numpy as np

from triage.config import Config
from triage.data import PoolTicket, Ticket
from triage.labels import Urgency
from triage.language import detect_language
from triage.schemas import (
    ClarityResult,
    LanguageResult,
    MissingInfoResult,
    RoutingResult,
    TriageResult,
    TraceStep,
    TopicResult,
    UrgencyResult,
)
from triage.tools.knn import KnnIndex
from triage.tools.missing_info import MissingInfoChecker, safety_check
from triage.tools.routing import route
from triage.tools.topic import TopicClassifier
from triage.tools.urgency import UrgencyScorer


class TriageAgent:
    def __init__(
        self,
        cfg: Config,
        embedder,
        pool: list[PoolTicket] | None = None,
        pool_vectors: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.embedder = embedder
        self.pool_size = len(pool or [])
        # Two views of the same pool vectors: the neighbours vote on topic and on urgency.
        knn_topic = knn_urgency = None
        if pool:
            if pool_vectors is None:
                pool_vectors = embedder.encode([entry.text for entry in pool])
            knn_topic = KnnIndex(pool_vectors, [entry.topic.value for entry in pool], cfg.knn_k)
            knn_urgency = KnnIndex(pool_vectors, [entry.urgency.value for entry in pool], cfg.knn_k)
        self._topics = TopicClassifier(cfg, embedder, knn_topic)
        self._urgency = UrgencyScorer(cfg, embedder, knn_urgency)
        self._missing = MissingInfoChecker(cfg, embedder)

    def triage_batch(
        self,
        tickets: list[Ticket],
        vectors: np.ndarray | None = None,
        on_result=None,
    ) -> list[TriageResult]:
        """Triage a batch: embed all texts in one call (the only slow part), then decide
        each ticket on its own vector and report it through `on_result` at once.
        `vectors` lets a caller reuse embeddings it already has."""
        results: list[TriageResult] = []
        if vectors is None:
            vectors = self.embedder.encode([ticket.text for ticket in tickets])
        for ticket, vector in zip(tickets, vectors):
            result = self.triage(ticket, vector)
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    def triage(self, ticket: Ticket, vector: np.ndarray) -> TriageResult:
        cfg = self.cfg
        trace: list[TraceStep] = []

        # 1. Language: decides the template language and whether a human must take over.
        language = detect_language(ticket.text, cfg, fallback=ticket.language_dataset)
        trace.append(
            TraceStep(step="language", ran=True, reason=self._language_reason(language), detail=language.model_dump())
        )

        # 2. Zero-shot topic. The clarity gate needs its margin as a second signal.
        topic = self._topics.classify(vector, cfg, allow_second_opinion=False)
        trace.append(
            TraceStep(
                step="topic",
                ran=True,
                reason=f"{topic.zero_shot_topic.value}, margin {topic.margin:.3f} over {topic.runner_up.value}",
                detail=topic.scores,
            )
        )

        # 3. Clarity gate: is there an identifiable problem or request at all?
        clarity = self._missing.clarity_gate(ticket.text, vector, cfg, topic.margin)
        blocked = clarity.needs_more_info
        trace.append(
            TraceStep(
                step="clarity_gate",
                ran=True,
                reason=f"blocked ({', '.join(clarity.reasons)})" if blocked else "passed",
                detail=clarity.model_dump(),
            )
        )

        # 4. Second opinion: only on a low margin and on an actionable ticket.
        if not blocked and topic.margin < cfg.topic_margin:
            topic = self._topics.classify(vector, cfg, allow_second_opinion=True)
        trace.append(
            TraceStep(
                step="second_opinion",
                ran=topic.second_opinion_ran,
                reason=self._second_opinion_reason(topic, blocked),
                detail={"knn_topic": topic.knn_topic.value if topic.knn_topic else None, "votes": topic.knn_votes},
            )
        )

        # 5. Urgency: not assessed for a blocked ticket, there is no problem text to judge.
        urgency = None if blocked else self._urgency.assess(vector, cfg)
        final_urgency = urgency.urgency if urgency else Urgency.MEDIUM
        trace.append(
            TraceStep(
                step="urgency",
                ran=urgency is not None,
                reason="skipped: blocked ticket, set to Medium" if urgency is None else f"{final_urgency.value} ({urgency.fusion_rule})",
                detail={} if urgency is None else urgency.model_dump(),
            )
        )

        # 6. Reference slots: templated questions, never a reason to block.
        info = self._missing.reference_questions(
            ticket.text, topic.topic, language.language, blocked, cfg.max_questions, uncertain=topic.uncertain
        )
        trace.append(
            TraceStep(
                step="reference_slots",
                ran=bool(info.missing_slots),
                reason=f"missing: {', '.join(info.missing_slots)}" if info.missing_slots else "nothing missing",
                detail=info.model_dump(),
            )
        )

        # 7. Safety net.
        safety = safety_check(ticket.text)
        trace.append(
            TraceStep(step="safety_net", ran=bool(safety), reason=f"matched: {', '.join(safety)}" if safety else "no signal")
        )

        # 8. Routing: the deterministic table.
        routing = route(
            topic.topic,
            final_urgency,
            needs_more_info=blocked,
            topic_uncertain=topic.uncertain,
            language_supported=language.supported,
            language=language.language,
            safety_categories=safety,
        )
        trace.append(
            TraceStep(step="routing", ran=True, reason=f"{routing.rule}: {routing.explanation}", detail={"action": routing.action.value})
        )

        # 9. Assemble the validated output.
        return TriageResult(
            ticket_id=ticket.ticket_id,
            body_hash=ticket.body_hash,
            language=language.language,
            language_supported=language.supported,
            snippet=ticket.snippet,
            topic=topic.topic,
            urgency=final_urgency,
            next_action=routing.action,
            needs_more_info=blocked,
            topic_confidence=topic.margin,
            self_service_key=routing.self_service_key,
            clarification_questions=info.clarification_questions,
            notes=self._notes(clarity, topic, urgency, info, safety, routing),
            zero_shot_topic=topic.zero_shot_topic,
            zero_shot_urgency=urgency.zero_shot_urgency if urgency else None,
            knn_urgency=urgency.knn_urgency if urgency else None,
            fusion_rule=urgency.fusion_rule if urgency else "not_assessed",
            second_opinion_ran=topic.second_opinion_ran,
            second_opinion_adopted=topic.second_opinion_adopted,
            topic_uncertain=topic.uncertain,
            routing_rule=routing.rule,
            safety_categories=safety,
            word_count=ticket.word_count,
            trace=trace,
        )

    def _second_opinion_reason(self, topic: TopicResult, blocked: bool) -> str:
        if topic.second_opinion_ran:
            if topic.second_opinion_adopted:
                verdict = "adopted" if topic.topic != topic.zero_shot_topic else "confirms the zero-shot topic"
            else:
                verdict = "neighbours disagree, topic marked uncertain"
            return f"{topic.knn_agreed} of {self.cfg.knn_k} nearest labelled tickets say {topic.knn_topic.value}: {verdict}"
        if blocked:
            return "skipped: ticket is blocked for clarification"
        if topic.margin >= self.cfg.topic_margin:
            return "not needed: margin above threshold"
        return "not available: no labelled pool, topic marked uncertain"

    @staticmethod
    def _language_reason(language: LanguageResult) -> str:
        if language.source == "metadata":
            text = f"detector unsure ({language.detected}, {language.confidence:.2f}); metadata language {language.language} used"
        elif language.source == "none":
            text = f"undetermined (best guess {language.detected}, {language.confidence:.2f})"
        else:
            text = f"detected {language.language} ({language.confidence:.2f})"
        return text if language.supported else text + "; no templates for this language"

    @staticmethod
    def _tally(votes: dict[str, int]) -> str:
        return ", ".join(f"{count} {label}" for label, count in sorted(votes.items(), key=lambda item: -item[1]))

    def _notes(
        self,
        clarity: ClarityResult,
        topic: TopicResult,
        urgency: UrgencyResult | None,
        info: MissingInfoResult,
        safety: list[str],
        routing: RoutingResult,
    ) -> str:
        """One evidence-based sentence per decision. No generative model is involved."""
        parts: list[str] = []
        if clarity.needs_more_info:
            parts.append(
                f"Blocked at the clarity gate ({', '.join(clarity.reasons)}, {clarity.word_count} words): "
                "no identifiable problem or request yet."
            )
            parts.append(
                f"Tentative topic {topic.zero_shot_topic.value} (margin {topic.margin:.3f}); "
                "urgency not assessed and set to Medium."
            )
        else:
            if topic.second_opinion_adopted and topic.topic != topic.zero_shot_topic:
                parts.append(
                    f"Topic {topic.topic.value}: zero-shot margin was low ({topic.margin:.3f} over "
                    f"{topic.runner_up.value}); nearest labelled tickets ({self._tally(topic.knn_votes)}) chose it, "
                    "so the second opinion was adopted."
                )
            elif topic.uncertain:
                parts.append(
                    f"Topic {topic.zero_shot_topic.value} is uncertain: margin low ({topic.margin:.3f} over "
                    f"{topic.runner_up.value}) and the nearest labelled tickets ({self._tally(topic.knn_votes)}) do not agree."
                )
            else:
                parts.append(f"Topic {topic.topic.value} (margin {topic.margin:.3f} over {topic.runner_up.value}).")
            parts.append(self._urgency_note(urgency))
        if info.missing_slots:
            parts.append(
                f"Reference data missing ({', '.join(info.missing_slots)}): clarification questions attached, triage not blocked."
            )
        if safety:
            parts.append(f"Safety net matched ({', '.join(safety)}).")
        parts.append(f"{routing.rule}: {routing.explanation}.")
        return " ".join(parts)

    def _urgency_note(self, urgency: UrgencyResult | None) -> str:
        assert urgency is not None  # only blocked tickets have no urgency, handled above
        level = urgency.urgency.value
        tally = self._tally(urgency.knn_votes)
        rule = urgency.fusion_rule
        if rule == "zero_shot_only":
            return f"Urgency {level} from the urgency descriptions (no labelled pool)."
        if rule in ("both_agree", "agree_low_confidence"):
            return f"Urgency {level}: urgency descriptions and nearest labelled tickets ({tally}) agree."
        if rule == "zero_shot_confident_knn_split":
            return f"Urgency {level} from the urgency descriptions; the nearest labelled tickets split ({tally})."
        if rule == "knn_confident_zero_shot_unsure":
            return f"Urgency {level}: nearest labelled tickets agree ({tally}); the descriptions were unsure."
        return (
            f"Urgency {level}: descriptions say {urgency.zero_shot_urgency.value}, nearest labelled tickets "
            f"({tally}) say {urgency.knn_urgency.value}; the higher level was taken because a missed "
            "urgent ticket costs more than a false alarm."
        )
