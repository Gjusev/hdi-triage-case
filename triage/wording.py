"""All human wording in one place.

Class texts for the zero-shot scorers, templated clarification questions, reference-slot
patterns, the safety-net keyword patterns and the self-service keys. The topic texts use
insurance vocabulary on purpose: the IT tickets of the dataset must be mapped to insurance
topics by meaning, never by the dataset's own queue labels. Wording and patterns were
tuned on the calibration split only (docs/ANALYSIS.md, Section 8).

Every topic has four texts per language so that no class wins just by having more
descriptions. The line between the two big classes is: Policy/Contract is *asking about
or changing the product*, Technical/Online Access is *something does not work*.
"""

import re
from typing import Iterable

from triage.labels import Topic, Urgency

TOPIC_TEXTS: dict[Topic, dict[str, list[str]]] = {
    Topic.POLICY: {
        "en": [
            "The customer has a question about their insurance contract, the coverage, terms, conditions or exclusions of their policy.",
            "The customer wants to change, update, extend or cancel their contract or policy, for example the address, insured persons or the coverage.",
            "The customer asks for information, documentation, instructions or advice on how to use, set up or integrate a product or feature.",
            "The customer requests a change, a new feature, an improvement or an update to the product, or gives feedback about it.",
        ],
        "de": [
            "Der Kunde hat eine Frage zu seinem Versicherungsvertrag, zum Versicherungsschutz, zu Bedingungen oder Ausschlüssen seiner Police.",
            "Der Kunde möchte seinen Vertrag ändern, anpassen, erweitern oder kündigen, zum Beispiel Adresse, versicherte Personen oder Deckung.",
            "Der Kunde wünscht Informationen, Unterlagen, Anleitungen oder Beratung zur Nutzung, Einrichtung oder Integration eines Produkts oder einer Funktion.",
            "Der Kunde wünscht eine Änderung, eine neue Funktion, eine Verbesserung oder ein Update des Produkts, oder gibt dazu Feedback.",
        ],
    },
    Topic.CLAIMS: {
        "en": [
            "The customer reports damaged, defective or lost property, or an incident such as an accident, water damage, breakage or theft.",
            "The customer wants to file, update or check the status of a claim, or asks for compensation, reimbursement, a refund or a replacement.",
            "The customer returns or exchanges a damaged or faulty product, or complains about a warranty case.",
            "The customer reports a loss, an accident, a stolen or defective device and wants to know what to do next or whether it is covered.",
        ],
        "de": [
            "Der Kunde meldet einen Schaden: beschädigtes, defektes oder verlorenes Eigentum, ein Unfall, Wasserschaden, Bruch oder Diebstahl.",
            "Der Kunde möchte einen Schaden melden oder aktualisieren, den Status seiner Schadenregulierung erfragen oder um Entschädigung, Erstattung, Rückerstattung oder Ersatz bitten.",
            "Der Kunde gibt ein beschädigtes oder mangelhaftes Produkt zurück oder um, oder reklamiert einen Garantiefall.",
            "Der Kunde meldet einen Verlust, einen Unfall, ein gestohlenes oder defektes Gerät und möchte wissen, wie es weitergeht oder ob das abgedeckt ist.",
        ],
    },
    Topic.BILLING: {
        "en": [
            "The customer has a question or problem with an invoice, a charge, a debit, a payment, a refund of fees, a price or their account balance.",
            "The customer was charged twice or incorrectly, disputes an amount, or asks about payment methods, instalments or billing documents.",
            "The customer asks about prices, fees, billing plans, payment options or the cost of a product or an upgrade.",
            "The customer wants a receipt, an invoice copy, a credit note or the correction of a charge, or reports a refund that has not arrived.",
        ],
        "de": [
            "Der Kunde hat eine Frage oder ein Problem mit einer Rechnung, einer Abbuchung, einer Zahlung, einer Gebührenerstattung, einem Preis oder seinem Kontostand.",
            "Der Kunde wurde doppelt oder falsch abgebucht, widerspricht einem Betrag oder fragt nach Zahlungswegen, Raten oder Rechnungsunterlagen.",
            "Der Kunde fragt nach Preisen, Gebühren, Abrechnungsmodellen, Zahlungsoptionen oder den Kosten für ein Produkt oder eine Erweiterung.",
            "Der Kunde möchte eine Quittung, eine Rechnungskopie, eine Gutschrift oder die Korrektur einer Abbuchung oder meldet eine ausstehende Rückerstattung.",
        ],
    },
    Topic.TECHNICAL: {
        "en": [
            "The customer cannot log in to the online portal or the app, forgot the password, or has an account or access problem.",
            "The website, the app, the customer portal or an online service is down, slow, shows an error message or does not work as expected.",
            "The customer reports a technical malfunction, a bug, a crash, a connectivity problem, an outage or a maintenance issue.",
            "The customer reports a security incident such as unauthorised access, a virus, a phishing attack or a data breach.",
        ],
        "de": [
            "Der Kunde kann sich nicht im Online-Portal oder in der App anmelden, hat das Passwort vergessen oder hat ein Konto- oder Zugriffsproblem.",
            "Die Website, die App, das Kundenportal oder ein Online-Dienst ist nicht erreichbar, langsam, zeigt eine Fehlermeldung oder funktioniert nicht wie erwartet.",
            "Der Kunde meldet eine technische Störung, einen Fehler, einen Absturz, ein Verbindungsproblem, einen Ausfall oder ein Wartungsproblem.",
            "Der Kunde meldet einen Sicherheitsvorfall wie unberechtigten Zugriff, einen Virus, einen Phishing-Angriff oder eine Datenpanne.",
        ],
    },
    Topic.OTHER: {
        "en": [
            "The message is about marketing campaigns, sales strategy, events, job applications, recruiting or internal organisation, not about an insurance product or a claim.",
            "The message is spam, advertising or unrelated content, or it cannot be assigned to any insurance topic.",
            "The message is a survey, a newsletter, a forwarded article or an internal note, and not a request from a customer about an insurance matter.",
            "The customer asks about something outside the insurance contract, for example opening hours, addresses, press or sponsorship.",
        ],
        "de": [
            "Die Nachricht betrifft Marketingkampagnen, Vertriebsstrategie, Veranstaltungen, Bewerbungen, Recruiting oder interne Organisation und weder ein Versicherungsprodukt noch einen Schaden.",
            "Die Nachricht ist Spam, Werbung oder irrelevanter Inhalt oder lässt sich keinem Versicherungsthema zuordnen.",
            "Die Nachricht ist eine Umfrage, ein Newsletter, ein weitergeleiteter Artikel oder eine interne Notiz und keine Anfrage eines Kunden in einer Versicherungssache.",
            "Der Kunde fragt nach etwas außerhalb des Versicherungsvertrags, zum Beispiel Öffnungszeiten, Adressen, Presse oder Sponsoring.",
        ],
    },
}

# Three levels separated by what the customer needs: an answer, a fix, or immediate help.
# One text per language and level, so that no level wins by having more descriptions.
URGENCY_TEXTS: dict[Urgency, dict[str, list[str]]] = {
    Urgency.HIGH: {
        "en": [
            "Emergency: a service is down or blocked right now, an accident or damage is happening, data is lost or stolen, and the customer needs help immediately.",
        ],
        "de": [
            "Notfall: Ein Dienst ist gerade ausgefallen oder gesperrt, ein Unfall oder Schaden geschieht, Daten sind verloren oder gestohlen, und der Kunde braucht sofort Hilfe.",
        ],
    },
    Urgency.MEDIUM: {
        "en": [
            "A problem that should be fixed soon but is not an emergency: something does not work correctly, a feature fails or a result is wrong, but work can continue.",
        ],
        "de": [
            "Ein Problem, das bald behoben werden sollte, aber kein Notfall ist: Etwas funktioniert nicht richtig, eine Funktion versagt oder ein Ergebnis ist falsch, aber die Arbeit kann weitergehen.",
        ],
    },
    Urgency.LOW: {
        "en": [
            "A simple question or request: information, documentation, advice, feedback, a feature wish or a routine change; nothing is broken.",
        ],
        "de": [
            "Eine einfache Frage oder Anfrage: Information, Dokumentation, Beratung, Feedback, ein Verbesserungswunsch oder eine routinemäßige Änderung; nichts ist kaputt.",
        ],
    },
}

# Two "classes" for the clarity gate. "Specific" covers both a described problem and a
# clear question or request: a simple coverage question is a perfectly actionable ticket
# and must not be blocked as vague.
CLARITY_TEXTS: dict[str, dict[str, list[str]]] = {
    "specific": {
        "en": [
            "A clear message that says what the customer wants: a described problem with what happened and when, or a concrete question or request about a product, a coverage or a service.",
            "The customer gives enough detail to act on: what the issue or request is about, and what they expect from support.",
        ],
        "de": [
            "Eine klare Nachricht, die sagt, was der Kunde möchte: ein beschriebenes Problem mit dem, was wann passiert ist, oder eine konkrete Frage oder Anfrage zu einem Produkt, einem Versicherungsschutz oder einem Service.",
            "Der Kunde liefert genug Details, um darauf zu reagieren: worum es bei Problem oder Anfrage geht und was er vom Support erwartet.",
        ],
    },
    "vague": {
        "en": [
            "A very short or vague message without any details: the customer only asks for help or only says that something does not work.",
            "A message from which nobody can tell what the customer wants: no issue, no question and no request is recognisable.",
        ],
        "de": [
            "Eine sehr kurze oder vage Nachricht ohne Details: Der Kunde bittet nur um Hilfe oder sagt nur, dass etwas nicht funktioniert.",
            "Eine Nachricht, aus der niemand erkennen kann, was der Kunde möchte: kein Problem, keine Frage und keine Anfrage ist erkennbar.",
        ],
    },
}

# Templated clarification questions, customer-facing, in the ticket's language.
# "detail" is asked when triage is blocked, "topic" when the topic stays uncertain, and the
# others fill missing reference data.
QUESTIONS: dict[str, dict[str, str]] = {
    "en": {
        "detail": "Please describe your concern in more detail: what happened, and what can we do for you?",
        "topic": "Which product or service does your request concern?",
        "reference": "Please add your policy or contract number (or customer number) so we can match your request.",
        "date": "When did the issue occur (date and time)?",
        "error": "Which error message or error code did you see?",
    },
    "de": {
        "detail": "Bitte beschreiben Sie Ihr Anliegen genauer: Was ist passiert, und was können wir für Sie tun?",
        "topic": "Um welches Produkt oder welcher Service geht es in Ihrer Anfrage?",
        "reference": "Bitte teilen Sie uns Ihre Vertrags- bzw. Policennummer (oder Kundennummer) mit, damit wir Ihre Anfrage zuordnen können.",
        "date": "Wann ist das Problem aufgetreten (Datum und Uhrzeit)?",
        "error": "Welche Fehlermeldung oder welcher Fehlercode wurde angezeigt?",
    },
}

# Which reference slots matter for which topic (asked in this order), and how to spot
# them in the text. Regular expressions are a rule-based complement to the model-based
# clarity gate: they only produce questions, they never block a ticket.
TOPIC_SLOTS: dict[Topic, tuple[str, ...]] = {
    Topic.CLAIMS: ("reference", "date"),
    Topic.BILLING: ("reference", "date"),
    Topic.TECHNICAL: ("error", "date", "reference"),
    Topic.POLICY: ("reference",),
    Topic.OTHER: (),
}

SLOT_PATTERNS: dict[str, re.Pattern[str]] = {
    "reference": re.compile(
        r"(?i)\b(?:policy|contract|claim|customer|vertrags?|policen?|schaden|vorgangs|kunden)"
        r"\s*(?:no\.?|number|nr\.?|nummer|id|#)\s*:?\s*[a-z0-9-]{3,}"
        r"|\b[A-Z]{2,}-\d{3,}\b"
    ),
    "date": re.compile(
        r"(?i)\b(?:today|yesterday|tomorrow|last (?:night|week|month)|"
        r"\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{2}-\d{2}|"
        r"heute|gestern|morgen|letzte[nrs]?\s+(?:nacht|woche|monat))\b"
    ),
    "error": re.compile(r"(?i)\b(?:errors?|exception|fehler\w*)\b|\b[45]\d{2}\b"),
}

# Safety net: a keyword hit escalates. The data-breach pattern asks for incident wording
# rather than a mere mention, because the dataset also talks about security in consulting
# requests; the regulator pattern names authorities instead of the word "regulatory".
SAFETY_PATTERNS: dict[str, re.Pattern[str]] = {
    "fraud": re.compile(r"(?i)\b(fraud\w*|scam|betr(?:ü|ue|u)g\w*)"),
    "legal": re.compile(
        r"(?i)\b(lawyer|attorney|solicitor|legal action|legal steps|lawsuit|courts?|"
        r"anw(?:ä|ae)lt\w*|rechtsanwalt\w*|klage\w*|verklag\w*|gericht\w*|rechtliche schritte)"
    ),
    "regulator": re.compile(
        r"(?i)\b(bafin|ombuds\w*|aufsichtsbeh(?:ö|oe)rde\w*|bundesanstalt\w*|finanzaufsicht\w*)\b"
        r"|\b(?:complaint\w*|complain\w*|beschwerde\w*)\s+(?:to|with|bei|an)\s+(?:the\s+)?(?:regulators?|supervisory authority)\b"
    ),
    "data_breach": re.compile(
        r"(?i)\b(?:data breach|datenpanne\w*|security breach|sicherheitsverletzung\w*)\b"
        r"|\bunauthori[sz]ed access\s+(?:was\s+|has been\s+|had been\s+|is being\s+)?(?:detected|discovered|gained|attempted|found|occurred)\b"
        r"|\bunbefugte\w*\s+(?:zugang|zugriff)\b|\bunberechtigt\w*\s+(?:zugang|zugriff)\b"
    ),
    "complaint": re.compile(r"(?i)\b(formal complaint|official complaint|beschwerde\w*|reklamation\w*)"),
}

# Placeholder keys that a knowledge base would resolve to a real FAQ or self-service page.
SELF_SERVICE_KEYS: dict[Topic, str] = {
    Topic.CLAIMS: "faq/claims/how-to-report-a-claim",
    Topic.BILLING: "faq/billing/invoices-and-payments",
    Topic.TECHNICAL: "faq/technical/online-portal-access",
    Topic.POLICY: "faq/policy/coverage-and-contract",
    Topic.OTHER: "faq/general/contact-and-service",
}


def flatten(texts_by_label: dict, languages: Iterable[str]) -> dict[str, list[str]]:
    """{label: {lang: [texts]}} -> {label value: [texts of all given languages]}."""
    flat: dict[str, list[str]] = {}
    for label, by_lang in texts_by_label.items():
        key = label.value if hasattr(label, "value") else str(label)
        flat[key] = [text for lang in languages for text in by_lang.get(lang, [])]
    return flat
