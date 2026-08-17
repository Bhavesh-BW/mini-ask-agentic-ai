"""Deterministic memory normalization and token utility functions."""

import re
from typing import Set


def normalize_memory_text(text: str) -> str:
    """Normalize memory text for fast deterministic canonical comparison.

    Performs:
    1. Lowercase conversion.
    2. Strips surrounding punctuation, quotes, and symbols.
    3. Normalizes internal whitespace to single spaces.
    """
    if not text:
        return ""

    lowered = text.lower().strip()
    # Replace punctuation and special characters with single space
    cleaned = re.sub(r"[^\w\s]", " ", lowered)
    # Collapse multiple whitespace characters into single space
    normalized = re.sub(r"\s+", " ", cleaned).strip()
    return normalized


def extract_memory_tokens(text: str) -> Set[str]:
    """Extract a set of lowercase alphanumeric word tokens from memory text."""
    normalized = normalize_memory_text(text)
    if not normalized:
        return set()
    return set(normalized.split())


def is_exact_normalized_match(text1: str, text2: str) -> bool:
    """Check if two memory strings are identical after deterministic normalization.

    Used strictly as a zero-LLM fast-path check when strings are functionally identical
    aside from punctuation, casing, or formatting.
    """
    return normalize_memory_text(text1) == normalize_memory_text(text2)
