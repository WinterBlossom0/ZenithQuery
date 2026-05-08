"""Text utilities without regex hardcoding."""

from __future__ import annotations

from typing import Iterable


_SENTENCE_ENDINGS = {".", "!", "?"}


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation scanning.

    Args:
        text: Input text to split into sentences.

    Returns:
        List of sentence strings, split on '.', '!', and '?' characters.
    """
    sentences: list[str] = []
    current: list[str] = []
    for ch in text:
        current.append(ch)
        if ch in _SENTENCE_ENDINGS:
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []

    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def tokenize_words(text: str, min_len: int = 1) -> list[str]:
    """Tokenize alphanumeric and hyphenated words without regex.

    Args:
        text: Input text to tokenize.
        min_len: Minimum token length to include in results.

    Returns:
        List of lowercased tokens containing only alphanumeric characters
        and hyphens, filtered by minimum length.
    """
    tokens: list[str] = []
    current: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "-":
            current.append(ch)
        else:
            if current:
                token = "".join(current).strip("-")
                if len(token) >= min_len:
                    tokens.append(token)
                current = []
    if current:
        token = "".join(current).strip("-")
        if len(token) >= min_len:
            tokens.append(token)
    return tokens


def unique_normalized(items: Iterable[str]) -> list[str]:
    """Lowercase-strip and dedupe while preserving order.

    Args:
        items: Iterable of strings to normalize and deduplicate.

    Returns:
        List of unique lowercased, stripped strings in first-seen order.
    """
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        norm = item.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out
