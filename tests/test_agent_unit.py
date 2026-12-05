"""Unit tests of the orchestrator: fake embedder, one-marker class texts, real language detector."""

import pytest

from triage.agent import TriageAgent
from triage.config import Config
from triage.data import PoolTicket
from triage.labels import Action, Topic, Urgency
from triage.tools.urgency import UrgencyScorer
from tests.fakes import FakeEmbedder, make_ticket

STEP_ORDER = ["language", "topic", "clarity_gate", "second_opinion", "urgency", "reference_slots", "safety_net", "routing"]
TWO_MARKERS = "I cannot login to the portal and the invoice page is also broken for me today"
LOGIN_SOON = "I cannot login to the customer portal since this morning, please fix it soon"


def build_agent(pool=None, **overrides) -> TriageAgent:
    return TriageAgent(Config().with_overrides(**overrides), FakeEmbedder(), pool)


def pool_of(text: str, topic: Topic, urgency: Urgency, size: int = 5):
    return [PoolTicket(text=text, topic=topic, urgency=urgency) for _ in range(size)]


def ran(result, step: str) -> bool:
    return next(step_entry for step_entry in result.trace if step_entry.step == step).ran


@pytest.mark.usefixtures("fake_wording")
def test_normal_ticket_is_classified_and_routed():
    result = build_agent().triage_batch([make_ticket(LOGIN_SOON)])[0]
    assert result.topic is Topic.TECHNICAL
    assert result.urgency is Urgency.MEDIUM
    assert result.next_action is Action.TECHNICAL
    assert not result.needs_more_info
    assert result.language == "en"
    assert len(result.clarification_questions) == 3  # error, date and reference are all missing
    assert [entry.step for entry in result.trace] == STEP_ORDER
    assert ran(result, "second_opinion") is False  # margin 1.0: no second opinion needed
    assert "Topic Technical/Online Access (margin 1.000" in result.notes


@pytest.mark.usefixtures("fake_wording")
def test_very_short_ticket_requests_more_information():
    agent = build_agent(pool=pool_of("login urgent", Topic.TECHNICAL, Urgency.HIGH))
    result = agent.triage_batch([make_ticket("help!!")])[0]
    assert result.needs_more_info
    assert result.next_action is Action.REQUEST_INFO
    assert result.urgency is Urgency.MEDIUM  # not assessed, neutral default
    assert result.zero_shot_urgency is None
    assert ran(result, "urgency") is False and ran(result, "second_opinion") is False
    assert result.clarification_questions[0].startswith("Please describe your concern")


@pytest.mark.usefixtures("fake_wording")
def test_vague_ticket_is_blocked_even_when_long_enough():
    text = "This message is vague and does not really say anything about what happened here"
    result = build_agent().triage_batch([make_ticket(text)])[0]
    assert result.needs_more_info
    assert result.next_action is Action.REQUEST_INFO


@pytest.mark.usefixtures("fake_wording")
def test_a_clear_topic_passes_the_gate_however_vague_it_sounds():
    # reads like a cry for help, but the topic is unmistakable: triage it, do not block it
    text = "This may sound vague but I simply cannot login to the customer portal at all today"
    result = build_agent().triage_batch([make_ticket(text)])[0]
    assert not result.needs_more_info
    assert result.topic is Topic.TECHNICAL


@pytest.mark.usefixtures("fake_wording")
def test_second_opinion_adopts_a_clear_neighbour_vote():
    agent = build_agent(pool=pool_of("login problem", Topic.TECHNICAL, Urgency.MEDIUM))
    result = agent.triage_batch([make_ticket(TWO_MARKERS)])[0]
    assert ran(result, "second_opinion") is True
    assert result.second_opinion_adopted and not result.topic_uncertain
    assert result.zero_shot_topic is Topic.BILLING  # the tie went to the first class
    assert result.topic is Topic.TECHNICAL  # the neighbours corrected it


@pytest.mark.usefixtures("fake_wording")
def test_split_neighbours_leave_the_topic_uncertain_and_escalate():
    pool = pool_of("login problem", Topic.TECHNICAL, Urgency.MEDIUM, 2) + pool_of("invoice problem", Topic.BILLING, Urgency.MEDIUM, 2) + pool_of("contract problem", Topic.POLICY, Urgency.LOW, 1)
    result = build_agent(pool=pool).triage_batch([make_ticket(TWO_MARKERS)])[0]
    assert ran(result, "second_opinion") is True
    assert result.topic_uncertain and not result.second_opinion_adopted
    assert result.next_action is Action.ESCALATE and result.routing_rule == "R5"
    assert result.clarification_questions[0] == "Which product or service does your request concern?"


@pytest.mark.usefixtures("fake_wording")
def test_without_a_pool_a_low_margin_stays_uncertain():
    result = build_agent().triage_batch([make_ticket(TWO_MARKERS)])[0]
    assert result.topic_uncertain and ran(result, "second_opinion") is False


@pytest.mark.usefixtures("fake_wording")
def test_urgency_disagreement_resolves_to_the_higher_level():
    text = "I only have a question about my contract and need some information about it"
    agent = build_agent(pool=pool_of("contract question", Topic.POLICY, Urgency.HIGH))
    result = agent.triage_batch([make_ticket(text)])[0]
    assert (result.zero_shot_urgency, result.knn_urgency) == (Urgency.LOW, Urgency.HIGH)
    assert result.urgency is Urgency.HIGH
    assert result.fusion_rule == "disagreement_higher_wins"
    assert "the higher level was taken" in result.notes


@pytest.mark.usefixtures("fake_wording")
def test_confident_descriptions_win_when_the_neighbours_split():
    pool = pool_of("login soon", Topic.TECHNICAL, Urgency.HIGH, 2) + pool_of("login soon", Topic.TECHNICAL, Urgency.LOW, 2) + pool_of("login soon", Topic.TECHNICAL, Urgency.MEDIUM, 1)
    result = build_agent(pool=pool).triage_batch([make_ticket(LOGIN_SOON)])[0]
    assert result.urgency is Urgency.MEDIUM
    assert result.fusion_rule == "zero_shot_confident_knn_split"


@pytest.mark.usefixtures("fake_wording")
def test_claims_are_created_or_escalated_by_urgency():
    urgent = build_agent().triage_batch([make_ticket("Water is coming in, the damage is urgent and I need help right now")])[0]
    assert (urgent.topic, urgent.urgency) == (Topic.CLAIMS, Urgency.HIGH)
    assert (urgent.next_action, urgent.routing_rule) == (Action.ESCALATE, "R6a")
    soon = build_agent().triage_batch([make_ticket("The damage to my car should be looked at soon, please advise")])[0]
    assert (soon.topic, soon.next_action, soon.routing_rule) == (Topic.CLAIMS, Action.CLAIM, "R6b")


@pytest.mark.usefixtures("fake_wording")
def test_safety_net_escalates_an_otherwise_normal_ticket():
    text = "I cannot login to the portal and my lawyer will contact you about this soon"
    result = build_agent().triage_batch([make_ticket(text)])[0]
    assert result.safety_categories == ["legal"]
    assert (result.next_action, result.routing_rule) == (Action.ESCALATE, "R2")


@pytest.mark.usefixtures("fake_wording")
def test_unsupported_language_goes_to_a_human():
    text = "No puedo acceder a mi cuenta en línea desde ayer y necesito ayuda con mi factura urgentemente"
    result = build_agent().triage_batch([make_ticket(text)])[0]
    assert result.language == "es" and not result.language_supported
    assert (result.next_action, result.routing_rule) == (Action.ESCALATE, "R1")


@pytest.mark.usefixtures("fake_wording")
def test_german_ticket_receives_german_questions():
    text = "Ich habe eine Frage zu meinem Vertrag und möchte wissen, ob mein Fahrrad versichert ist"
    agent = build_agent(pool=pool_of("contract", Topic.POLICY, Urgency.LOW))
    result = agent.triage_batch([make_ticket(text, language="de")])[0]
    assert result.language == "de"
    assert result.topic is Topic.POLICY
    assert result.clarification_questions[0].startswith("Bitte teilen Sie uns")


@pytest.mark.usefixtures("fake_wording")
def test_present_reference_data_is_not_asked_for():
    text = "I cannot login to the customer portal since this morning, please fix it soon, error 500 shown"
    result = build_agent().triage_batch([make_ticket(text)])[0]
    assert not result.needs_more_info
    assert "error" not in result.trace[5].detail["missing_slots"]
    assert any("policy or contract number" in question for question in result.clarification_questions)


@pytest.mark.usefixtures("fake_wording")
def test_batch_keeps_order_and_returns_complete_results():
    tickets = [make_ticket(LOGIN_SOON, ticket_id=f"R{index:05d}") for index in range(3)]
    results = build_agent().triage_batch(tickets)
    assert [entry.ticket_id for entry in results] == [ticket.ticket_id for ticket in tickets]
    assert all(entry.notes and len(entry.trace) == 8 for entry in results)
    assert results[0].to_csv_row()["next_action"] == "forward_to_technical_support"


@pytest.mark.parametrize(
    "zero_shot, margin, knn, agreed, expected, rule",
    [
        (Urgency.LOW, 0.1, None, 0, Urgency.LOW, "zero_shot_only"),
        (Urgency.LOW, 0.1, Urgency.LOW, 3, Urgency.LOW, "both_agree"),
        (Urgency.LOW, 0.001, Urgency.LOW, 5, Urgency.LOW, "agree_low_confidence"),
        (Urgency.HIGH, 0.1, Urgency.LOW, 2, Urgency.HIGH, "zero_shot_confident_knn_split"),
        (Urgency.LOW, 0.001, Urgency.HIGH, 4, Urgency.HIGH, "knn_confident_zero_shot_unsure"),
        (Urgency.LOW, 0.1, Urgency.HIGH, 5, Urgency.HIGH, "disagreement_higher_wins"),
        (Urgency.LOW, 0.001, Urgency.HIGH, 2, Urgency.HIGH, "both_unsure_higher_wins"),
    ],
)
def test_fusion_rules(zero_shot, margin, knn, agreed, expected, rule):
    assert UrgencyScorer.fuse(zero_shot, margin, knn, agreed, Config()) == (expected, rule)
