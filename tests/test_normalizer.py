"""Unit tests for deterministic memory normalization utilities."""

from app.memory.normalizer import (
    extract_memory_tokens,
    is_exact_normalized_match,
    normalize_memory_text,
)


def test_normalize_memory_text_casing_and_punctuation() -> None:
    """Verify that casing, punctuation, and extra whitespace are cleanly normalized."""
    raw1 = "  User's name is Bhavesh.  "
    raw2 = "USER'S NAME IS BHAVESH"
    raw3 = "user s name is bhavesh"

    norm1 = normalize_memory_text(raw1)
    norm2 = normalize_memory_text(raw2)
    norm3 = normalize_memory_text(raw3)

    assert norm1 == norm2 == norm3
    assert norm1 == "user s name is bhavesh"


def test_extract_memory_tokens() -> None:
    """Verify that word tokens are cleanly extracted as a set."""
    text = "User is learning Agentic AI!"
    tokens = extract_memory_tokens(text)
    assert tokens == {"user", "is", "learning", "agentic", "ai"}


def test_is_exact_normalized_match() -> None:
    """Verify exact normalized matching handles trailing periods, quotes, and case."""
    t1 = "User prefers Python."
    t2 = 'user prefers python'
    t3 = '  User  prefers   Python! '
    t4 = "User prefers Go."

    assert is_exact_normalized_match(t1, t2) is True
    assert is_exact_normalized_match(t1, t3) is True
    assert is_exact_normalized_match(t1, t4) is False
