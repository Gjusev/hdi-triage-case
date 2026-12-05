"""Deterministic routing: one auditable table from the signals to a next action.

Rules are checked top to down; the first match wins. This is the one step where rules are
the technique and not a complement: the routing policy is a business rule that must stay
auditable and adjustable by a product owner without touching a model.

The table (docs/ANALYSIS.md, Section 7):

    R1   language detected but unsupported (no templates)      escalate
    R2   safety-net signal (fraud, legal, regulator, ...)      escalate
    R3   needs more information                                request information
    R4   language undetermined on an otherwise usable text     escalate
    R5   topic still uncertain after the second opinion        escalate
    R6   Claims/Damage: High -> escalate, else create/update claim
    R7   Billing/Payment: Low -> FAQ, else forward to billing
    R8   Technical/Online Access: Low -> FAQ, else forward to technical support
    R9   Policy/Contract: High -> escalate, else FAQ/self-service
    R10  Other: Low -> FAQ, else escalate
"""

from triage.labels import Action, Topic, Urgency
from triage.language import UNKNOWN
from triage.schemas import RoutingResult
from triage.wording import SELF_SERVICE_KEYS


def _faq(topic: Topic, rule: str, explanation: str) -> RoutingResult:
    return RoutingResult(
        action=Action.FAQ, rule=rule, explanation=explanation, self_service_key=SELF_SERVICE_KEYS[topic]
    )


def _escalate(rule: str, explanation: str) -> RoutingResult:
    return RoutingResult(action=Action.ESCALATE, rule=rule, explanation=explanation)


def route(
    topic: Topic,
    urgency: Urgency,
    *,
    needs_more_info: bool,
    topic_uncertain: bool,
    language_supported: bool,
    safety_categories: list[str],
    language: str = UNKNOWN,
) -> RoutingResult:
    if not language_supported and language != UNKNOWN:
        return _escalate("R1", f"language '{language}' has no question templates; a human handles the reply")
    if safety_categories:
        return _escalate("R2", f"safety net matched ({', '.join(safety_categories)})")
    if needs_more_info:
        return RoutingResult(
            action=Action.REQUEST_INFO,
            rule="R3",
            explanation="no identifiable problem or request yet; ask the customer before routing",
        )
    if not language_supported:
        return _escalate("R4", "language undetermined; a human handles the reply")
    if topic_uncertain:
        return _escalate("R5", "topic uncertain after the second opinion; manual triage")

    label = f"{topic.value}, {urgency.value}"
    if topic is Topic.CLAIMS:
        if urgency is Urgency.HIGH:
            return _escalate("R6a", f"{label}: an urgent claim goes to a supervisor, who opens or updates it")
        return RoutingResult(action=Action.CLAIM, rule="R6b", explanation=f"{label}: create or update the claim")
    if topic is Topic.BILLING:
        if urgency is Urgency.LOW:
            return _faq(topic, "R7a", f"{label}: a simple billing question fits self-service")
        return RoutingResult(action=Action.BILLING, rule="R7b", explanation=f"{label}: forward to billing")
    if topic is Topic.TECHNICAL:
        if urgency is Urgency.LOW:
            return _faq(topic, "R8a", f"{label}: a simple access question fits self-service")
        return RoutingResult(action=Action.TECHNICAL, rule="R8b", explanation=f"{label}: forward to technical support")
    if topic is Topic.POLICY:
        if urgency is Urgency.HIGH:
            return _escalate("R9a", f"{label}: an urgent contract matter needs a supervisor")
        return _faq(topic, "R9b", f"{label}: answered by FAQ or self-service")
    if urgency is Urgency.LOW:
        return _faq(topic, "R10a", f"{label}: general information fits self-service")
    return _escalate("R10b", f"{label}: outside the insurance topics, a human decides")
