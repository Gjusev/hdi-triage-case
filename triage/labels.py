"""Label vocabularies and the weak-label mapping used for evaluation only."""

from enum import Enum


class Topic(str, Enum):
    """The five insurance topics required by the assignment."""

    POLICY = "Policy/Contract"
    CLAIMS = "Claims/Damage"
    BILLING = "Billing/Payment"
    TECHNICAL = "Technical/Online Access"
    OTHER = "Other"


class Urgency(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


# Higher value = more urgent; used for the "higher wins" fusion rule.
URGENCY_RANK = {Urgency.LOW: 0, Urgency.MEDIUM: 1, Urgency.HIGH: 2}


class Action(str, Enum):
    """Next actions. The first five come from the assignment; the sixth implements
    its goal statement "ask for more information"."""

    FAQ = "faq_self_service"
    CLAIM = "create_or_update_claim"
    BILLING = "forward_to_billing"
    TECHNICAL = "forward_to_technical_support"
    ESCALATE = "escalate_to_human_supervisor"
    REQUEST_INFO = "request_more_information"


# --- Weak labels: assumptions about how IT queues map to insurance topics. ---
# Used by evaluate.py and by the few-shot pool. Never shown to the classifier.
QUEUE_TO_TOPIC: dict[str, Topic] = {
    "Technical Support": Topic.TECHNICAL,
    "IT Support": Topic.TECHNICAL,
    "Service Outages and Maintenance": Topic.TECHNICAL,
    "Billing and Payments": Topic.BILLING,
    "Returns and Exchanges": Topic.CLAIMS,
    "Product Support": Topic.POLICY,
    "Customer Service": Topic.POLICY,
    "Sales and Pre-Sales": Topic.POLICY,
    "Human Resources": Topic.OTHER,
    "General Inquiry": Topic.OTHER,
}

# Queues whose insurance counterpart is not an interpretation but a direct match.
UNAMBIGUOUS_QUEUES = (
    "Technical Support",
    "IT Support",
    "Service Outages and Maintenance",
    "Billing and Payments",
)

PRIORITY_TO_URGENCY: dict[str, Urgency] = {
    "low": Urgency.LOW,
    "medium": Urgency.MEDIUM,
    "high": Urgency.HIGH,
}
