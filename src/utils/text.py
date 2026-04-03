"""Text processing helpers used by the ingestion layer."""

from __future__ import annotations

import re
from typing import List

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def clean_text(text: str) -> str:
    """Normalize line endings and trim extra spaces."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Keep paragraph newlines, only trim trailing spaces on each line.
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    return normalized.strip()


def split_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs using blank lines as separators."""
    if not text:
        return []
    paragraphs = re.split(r"\n\s*\n+", text)
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def split_sentences(paragraph: str) -> List[str]:
    """Split paragraph into sentence-like units using punctuation boundaries."""
    if not paragraph:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def count_words(text: str) -> int:
    """Count words with a deterministic regex tokenization rule."""
    return len(_WORD_RE.findall(text))
