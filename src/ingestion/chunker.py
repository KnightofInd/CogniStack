"""Phase 1 ingestion: context-preserving sliding window chunking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.utils.text import clean_text, count_words, split_paragraphs, split_sentences


@dataclass(frozen=True)
class ChunkConfig:
    """Configuration for semantic sliding-window chunking."""

    target_words: int = 700
    min_words: int = 500
    max_words: int = 1000
    overlap_ratio: float = 0.2

    def validate(self) -> None:
        if self.min_words <= 0:
            raise ValueError("min_words must be > 0")
        if self.min_words > self.target_words:
            raise ValueError("min_words must be <= target_words")
        if self.target_words > self.max_words:
            raise ValueError("target_words must be <= max_words")
        if not 0 < self.overlap_ratio < 1:
            raise ValueError("overlap_ratio must be between 0 and 1")


@dataclass(frozen=True)
class _SentenceUnit:
    text: str
    paragraph_index: int
    word_count: int


class SlidingWindowChunker:
    """Builds sentence-aware chunks with controlled overlap."""

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()
        self.config.validate()

    def chunk_document(self, document_text: str) -> List[Dict[str, object]]:
        """Convert a raw document into context-rich chunks.

        Returns a list of dictionaries so later phases can attach additional layers
        (summary/category/keywords) to each chunk without changing the structure.
        """
        sentence_units = self._build_sentence_units(document_text)
        if not sentence_units:
            return []

        chunks: List[Dict[str, object]] = []
        start = 0
        chunk_id = 1

        while start < len(sentence_units):
            end, window_words = self._expand_window(sentence_units, start)
            current_units = sentence_units[start:end]

            if end >= len(sentence_units) and window_words < self.config.min_words and chunks:
                prev_start = int(chunks[-1]["start_sentence_index"])
                merged_units = sentence_units[prev_start:end]
                chunks[-1]["text"] = self._join_units(merged_units)
                chunks[-1]["word_count"] = sum(unit.word_count for unit in merged_units)
                chunks[-1]["end_sentence_index"] = end - 1
                break

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": self._join_units(current_units),
                    "word_count": window_words,
                    "start_sentence_index": start,
                    "end_sentence_index": end - 1,
                }
            )
            chunk_id += 1

            if end >= len(sentence_units):
                break

            next_start = self._compute_next_start(sentence_units, start, end)
            start = end if next_start <= start else next_start

        return chunks

    def _build_sentence_units(self, document_text: str) -> List[_SentenceUnit]:
        cleaned = clean_text(document_text)
        paragraphs = split_paragraphs(cleaned)

        units: List[_SentenceUnit] = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            for sentence in split_sentences(paragraph):
                sentence_word_count = count_words(sentence)
                if sentence_word_count == 0:
                    continue
                units.append(
                    _SentenceUnit(
                        text=sentence,
                        paragraph_index=paragraph_index,
                        word_count=sentence_word_count,
                    )
                )

        return units

    def _expand_window(self, sentence_units: List[_SentenceUnit], start: int) -> tuple[int, int]:
        end = start
        total_words = 0

        while end < len(sentence_units):
            next_words = sentence_units[end].word_count

            if total_words + next_words > self.config.max_words and total_words >= self.config.min_words:
                break

            total_words += next_words
            end += 1

            if total_words >= self.config.target_words:
                break

        # Guarantee forward progress if the next sentence is unusually large.
        if end == start:
            end += 1
            total_words = sentence_units[start].word_count

        # Prefer meeting minimum size for the current chunk when possible.
        while end < len(sentence_units) and total_words < self.config.min_words:
            total_words += sentence_units[end].word_count
            end += 1

        return end, total_words

    def _compute_next_start(self, sentence_units: List[_SentenceUnit], start: int, end: int) -> int:
        overlap_target = max(1, int(self.config.target_words * self.config.overlap_ratio))
        overlap_words = 0
        next_start = end

        while next_start > start and overlap_words < overlap_target:
            next_start -= 1
            overlap_words += sentence_units[next_start].word_count

        # If overlap consumes the full chunk, skip overlap to avoid infinite loops.
        if next_start == start:
            return end
        return next_start

    @staticmethod
    def _join_units(sentence_units: List[_SentenceUnit]) -> str:
        if not sentence_units:
            return ""

        paragraph_blocks: List[str] = []
        current_paragraph = sentence_units[0].paragraph_index
        current_sentences: List[str] = []

        for unit in sentence_units:
            if unit.paragraph_index != current_paragraph:
                paragraph_blocks.append(" ".join(current_sentences).strip())
                current_sentences = [unit.text]
                current_paragraph = unit.paragraph_index
            else:
                current_sentences.append(unit.text)

        paragraph_blocks.append(" ".join(current_sentences).strip())
        return "\n\n".join(block for block in paragraph_blocks if block)
