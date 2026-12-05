"""Pydantic models: one per agent step plus the final TriageResult.

Every step returns a validated object, so a malformed intermediate result cannot travel
through the pipeline unnoticed.
"""

from typing import Any

from pydantic import BaseModel, Field

from triage.labels import Action, Topic, Urgency


class TraceStep(BaseModel):
    """One entry of the per-ticket trace: which step ran, and why."""

    step: str
    ran: bool
    reason: str = ""
    detail: dict[str, Any] = Field(default_factory=dict)


class LanguageResult(BaseModel):
    language: str  # ISO 639-1 code actually used, "und" if undetermined
    detected: str  # the detector's own top guess, even when it was too unsure to use
    confidence: float
    supported: bool  # class texts and question templates exist for this language
    source: str  # "detector", "metadata" (detector was unsure) or "none"


class ClarityResult(BaseModel):
    """Output of the clarity gate: can an identifiable problem or request be found?"""

    needs_more_info: bool
    reasons: list[str] = Field(default_factory=list)
    word_count: int
    specific: float  # similarity to the "specific request or problem" texts
    vague: float  # similarity to the "short or vague message" texts


class MissingInfoResult(BaseModel):
    missing_slots: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)


class TopicResult(BaseModel):
    topic: Topic  # final topic (zero-shot, possibly replaced by the second opinion)
    zero_shot_topic: Topic
    margin: float  # best class score minus second-best class score
    runner_up: Topic
    scores: dict[str, float]
    second_opinion_ran: bool = False
    second_opinion_adopted: bool = False
    knn_topic: Topic | None = None
    knn_agreed: int = 0
    knn_votes: dict[str, int] = Field(default_factory=dict)
    uncertain: bool = False  # low margin and no confident second opinion


class UrgencyResult(BaseModel):
    urgency: Urgency  # fused value
    zero_shot_urgency: Urgency
    zero_shot_margin: float
    knn_urgency: Urgency | None = None
    knn_agreed: int = 0
    knn_votes: dict[str, int] = Field(default_factory=dict)
    fusion_rule: str


class RoutingResult(BaseModel):
    action: Action
    rule: str
    explanation: str
    self_service_key: str | None = None


class TriageResult(BaseModel):
    """The final structured triage output for one ticket."""

    ticket_id: str
    body_hash: str
    language: str
    language_supported: bool
    snippet: str
    topic: Topic
    urgency: Urgency
    next_action: Action
    needs_more_info: bool
    # Margin between the two best classes before any second opinion; not a probability.
    topic_confidence: float
    self_service_key: str | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    notes: str = ""
    # Signals kept so that evaluate.py can compare zero-shot-only against fused results.
    zero_shot_topic: Topic
    zero_shot_urgency: Urgency | None = None  # None when the clarity gate blocked the ticket
    knn_urgency: Urgency | None = None
    fusion_rule: str = "not_assessed"
    second_opinion_ran: bool = False
    second_opinion_adopted: bool = False
    topic_uncertain: bool = False
    routing_rule: str
    safety_categories: list[str] = Field(default_factory=list)
    word_count: int = 0
    trace: list[TraceStep] = Field(default_factory=list)

    def to_csv_row(self) -> dict[str, Any]:
        """Flat row for the CSV deliverable; the trace stays in the JSON."""
        data = self.model_dump(mode="json")
        row = {
            key: data[key]
            for key in (
                "ticket_id",
                "language",
                "snippet",
                "topic",
                "urgency",
                "next_action",
                "needs_more_info",
                "topic_confidence",
                "clarification_questions",
                "notes",
                "self_service_key",
                "zero_shot_topic",
                "zero_shot_urgency",
                "knn_urgency",
                "topic_uncertain",
                "routing_rule",
                "safety_categories",
            )
        }
        row["clarification_questions"] = " | ".join(row["clarification_questions"])
        row["safety_categories"] = " | ".join(row["safety_categories"])
        return row
