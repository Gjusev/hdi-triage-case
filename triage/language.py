"""Language of a ticket: text detection first, channel metadata as fallback.

The calibration split showed why detection must lead: 128 of its 428 tickets labelled
"de" in the dataset are written in English. The detector was right, the metadata was
wrong. Metadata only steps in when the detector is unsure, which happens for very short
texts such as "Serverprobleme".
"""

from triage.config import Config
from triage.schemas import LanguageResult

# Languages the detector tells apart. EN and DE are "supported" (class texts and
# question templates exist); the others only serve to recognise a foreign-language ticket.
_DETECTABLE = (
    "ENGLISH",
    "GERMAN",
    "SPANISH",
    "FRENCH",
    "ITALIAN",
    "DUTCH",
    "PORTUGUESE",
    "POLISH",
    "RUSSIAN",
    "TURKISH",
)
UNKNOWN = "und"  # ISO 639 code for "undetermined"

_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from lingua import Language, LanguageDetectorBuilder  # heavy import, done once

        codes = [getattr(Language, name).iso_code_639_1 for name in _DETECTABLE]
        _detector = (
            LanguageDetectorBuilder.from_iso_codes_639_1(*codes).with_preloaded_language_models().build()
        )
    return _detector


def _detect(text: str) -> tuple[str, float]:
    """The detector's own best guess and its confidence, however low."""
    if not text.strip():
        return UNKNOWN, 0.0
    top = _get_detector().compute_language_confidence_values(text)[0]
    return top.language.iso_code_639_1.name.lower(), float(top.value)


def detect_language(text: str, cfg: Config, fallback: str | None = None) -> LanguageResult:
    """Resolve the language of a ticket.

    A confident detector wins. An unsure detector never guesses: the metadata language of
    the channel is used when there is one, otherwise the result is "undetermined".
    """
    detected, confidence = _detect(text)
    if confidence >= cfg.language_confidence:
        language, source = detected, "detector"
    elif fallback in cfg.languages:
        language, source = fallback, "metadata"
    else:
        language, source = UNKNOWN, "none"
    return LanguageResult(
        language=language,
        detected=detected,
        confidence=round(confidence, 3),
        supported=language in cfg.languages,
        source=source,
    )
