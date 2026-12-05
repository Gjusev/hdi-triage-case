"""Unit tests of the deterministic routing table."""

import pytest

from triage.labels import Action, Topic, Urgency
from triage.tools.routing import route

PLAIN = dict(needs_more_info=False, topic_uncertain=False, language_supported=True, safety_categories=[])


def test_every_topic_urgency_combination_maps_to_an_action():
    expected = {
        (Topic.CLAIMS, Urgency.HIGH): Action.ESCALATE,
        (Topic.CLAIMS, Urgency.MEDIUM): Action.CLAIM,
        (Topic.CLAIMS, Urgency.LOW): Action.CLAIM,
        (Topic.BILLING, Urgency.HIGH): Action.BILLING,
        (Topic.BILLING, Urgency.MEDIUM): Action.BILLING,
        (Topic.BILLING, Urgency.LOW): Action.FAQ,
        (Topic.TECHNICAL, Urgency.HIGH): Action.TECHNICAL,
        (Topic.TECHNICAL, Urgency.MEDIUM): Action.TECHNICAL,
        (Topic.TECHNICAL, Urgency.LOW): Action.FAQ,
        (Topic.POLICY, Urgency.HIGH): Action.ESCALATE,
        (Topic.POLICY, Urgency.MEDIUM): Action.FAQ,
        (Topic.POLICY, Urgency.LOW): Action.FAQ,
        (Topic.OTHER, Urgency.HIGH): Action.ESCALATE,
        (Topic.OTHER, Urgency.MEDIUM): Action.ESCALATE,
        (Topic.OTHER, Urgency.LOW): Action.FAQ,
    }
    for (topic, urgency), action in expected.items():
        assert route(topic, urgency, **PLAIN).action is action, (topic, urgency)


def test_faq_actions_carry_a_self_service_key():
    result = route(Topic.BILLING, Urgency.LOW, **PLAIN)
    assert result.action is Action.FAQ
    assert result.self_service_key == "faq/billing/invoices-and-payments"


@pytest.mark.parametrize(
    "overrides, action, rule",
    [
        (dict(language="es", language_supported=False), Action.ESCALATE, "R1"),
        (dict(safety_categories=["fraud"]), Action.ESCALATE, "R2"),
        (dict(needs_more_info=True, safety_categories=["fraud"]), Action.ESCALATE, "R2"),
        (dict(needs_more_info=True), Action.REQUEST_INFO, "R3"),
        (dict(language="und", language_supported=False), Action.ESCALATE, "R4"),
        (dict(topic_uncertain=True), Action.ESCALATE, "R5"),
    ],
)
def test_special_rules_and_their_order(overrides, action, rule):
    result = route(Topic.TECHNICAL, Urgency.MEDIUM, **{**PLAIN, **overrides})
    assert (result.action, result.rule) == (action, rule)


def test_a_blocked_ticket_with_undetermined_language_still_asks_for_information():
    result = route(Topic.TECHNICAL, Urgency.MEDIUM, **{**PLAIN, "needs_more_info": True, "language": "und", "language_supported": False})
    assert result.action is Action.REQUEST_INFO
