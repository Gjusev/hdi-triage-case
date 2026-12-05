"""End-to-end scenarios with the real embedding model and the production class texts.

They cover the ticket types the dataset does not contain: a very short ticket, a long
multi-issue ticket, spam, an out-of-scope request, a foreign-language ticket and a claim.
Run with:  python -m pytest -m integration
"""

import pytest

from triage.agent import TriageAgent
from triage.config import Config
from triage.data import load_split
from triage.embedder import Embedder
from triage.labels import Action, Topic
from tests.fakes import make_ticket

pytestmark = pytest.mark.integration

LONG_TICKET = (
    "Dear support team, I am writing about three things at once. First, my direct debit of 214.50 euros "
    "was taken twice this month and I would like the second amount refunded. Second, since the update I "
    "cannot log into the customer portal any more; the page shows error 500 and the password reset does "
    "not help. Third, I would like to know whether my household policy still covers my new e-bike or "
    "whether I have to add it to the contract. I tried the FAQ and called the hotline, but the line was "
    "busy for forty minutes and the FAQ does not mention double bookings. Could you please sort out the "
    "payment first, then the login, and send me the documents for the e-bike by post? I am a customer "
    "since 2018 and this is the first time that something like this happens, so I hope you can help me "
    "quickly. Please let me know if you need anything else from me, for example the bank statement."
)


@pytest.fixture(scope="module")
def agent():
    try:
        cfg = Config()
        try:
            pool = load_split(cfg, "pool")
        except Exception:  # dataset not present: run without the second opinion
            pool = None
        return TriageAgent(cfg, Embedder(cfg), pool)
    except Exception as error:  # model not cached and no network
        pytest.skip(f"embedding model not available: {error}")


def triage(agent, text, language=None):
    return agent.triage_batch([make_ticket(text, language)])[0]


def test_normal_english_ticket(agent):
    text = ("Dear support, since yesterday I cannot log into the customer portal. After entering my "
            "credentials I get error 403, and I need to upload documents for my claim by Friday. Please help.")
    result = triage(agent, text)
    assert result.topic is Topic.TECHNICAL
    assert not result.needs_more_info
    assert result.next_action in (Action.TECHNICAL, Action.ESCALATE)
    assert result.language == "en"
    assert any("policy or contract number" in question for question in result.clarification_questions)


def test_normal_german_ticket_gets_german_questions(agent):
    text = ("Sehr geehrte Damen und Herren, ich wurde diesen Monat doppelt abgebucht. Bitte erstatten "
            "Sie den Betrag von 120 Euro auf mein Konto. Vielen Dank im Voraus.")
    result = triage(agent, text)
    assert result.topic is Topic.BILLING
    assert result.next_action in (Action.BILLING, Action.ESCALATE, Action.FAQ)
    assert result.language == "de"
    assert result.clarification_questions[0].startswith("Bitte")


def test_very_short_ticket_requests_information(agent):
    result = triage(agent, "help!!")
    assert result.needs_more_info
    assert result.next_action is Action.REQUEST_INFO
    assert result.urgency.value == "Medium"
    assert result.clarification_questions[0].startswith("Please describe")


def test_long_multi_issue_ticket_is_triaged_not_blocked(agent):
    result = triage(agent, LONG_TICKET)
    assert not result.needs_more_info
    assert result.topic in (Topic.BILLING, Topic.TECHNICAL, Topic.POLICY)
    assert len(result.clarification_questions) <= 3
    assert len(result.trace) == 8 and result.notes


def test_spam_is_out_of_scope_and_escalated(agent):
    text = "Congratulations! You have been selected for a free iPhone. Click here to claim your prize now!"
    result = triage(agent, text)
    assert result.topic is Topic.OTHER
    assert result.next_action is Action.ESCALATE  # spam reads as urgent, so a human decides


def test_out_of_scope_request_is_other(agent):
    text = ("Good morning, could you tell me whether your Hannover office has a cafeteria and whether it "
            "is open to visitors? I am only asking for general information, there is no problem.")
    result = triage(agent, text)
    assert result.topic is Topic.OTHER
    assert result.next_action in (Action.FAQ, Action.ESCALATE)


def test_spanish_ticket_goes_to_a_human(agent):
    text = "No puedo acceder a mi cuenta en línea desde ayer y necesito ayuda con mi factura urgentemente."
    result = triage(agent, text)
    assert result.language == "es" and not result.language_supported
    assert (result.next_action, result.routing_rule) == (Action.ESCALATE, "R1")


def test_storm_damage_is_a_claim(agent):
    text = ("A storm damaged our roof last night and water is coming into the house. What do I need to "
            "do to file a claim under my home insurance? Please advise urgently.")
    result = triage(agent, text)
    assert result.topic is Topic.CLAIMS
    assert result.next_action in (Action.CLAIM, Action.ESCALATE)


def test_suspected_fraud_escalates(agent):
    text = ("I found a charge on my credit card that I never made. I believe this is fraud and I want "
            "my money back. Please investigate.")
    result = triage(agent, text)
    assert result.safety_categories == ["fraud"]
    assert (result.next_action, result.routing_rule) == (Action.ESCALATE, "R2")


def test_simple_coverage_question_is_policy_and_low(agent):
    text = ("Could you please tell me whether my household insurance covers bicycles against theft? "
            "I only need the information, there is no damage and no rush.")
    result = triage(agent, text)
    assert result.topic is Topic.POLICY
    assert result.next_action is Action.FAQ
    assert result.self_service_key == "faq/policy/coverage-and-contract"
