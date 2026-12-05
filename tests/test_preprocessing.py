"""Unit tests of the preprocessing helpers."""

from triage.preprocessing import build_text, clean_text, short_hash, snippet, word_count


def test_clean_text_unescapes_and_strips_markup():
    raw = "Sehr geehrtes Support-Team,\\n\\nich habe ein Problem<br>mit dem Portal &amp; dem Login."
    assert clean_text(raw) == "Sehr geehrtes Support-Team, ich habe ein Problem mit dem Portal & dem Login."


def test_clean_text_handles_missing_values_and_collapses_whitespace():
    assert clean_text(None) == ""
    assert clean_text("  a   b \t\n c ") == "a b c"


def test_build_text_uses_subject_and_body_or_whichever_exists():
    assert build_text("Login problem", "I cannot log in.") == "Login problem - I cannot log in."
    assert build_text("", "I cannot log in.") == "I cannot log in."
    assert build_text("Login problem", "") == "Login problem"


def test_word_count_snippet_and_hash():
    assert word_count("one two three") == 3
    assert snippet("abcdefgh", 4) == "abcd..."
    assert snippet("abcd", 4) == "abcd"
    assert short_hash("same text") == short_hash("same text")
    assert len(short_hash("any text")) == 8
