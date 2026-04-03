"""Phase 2: build multi-level representations for each chunk."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

from src.utils.text import split_sentences


@dataclass(frozen=True)
class PyramidConfig:
    """Configuration for building summary/category/keyword layers."""

    max_keywords: int = 12


class KnowledgePyramidBuilder:
    """Creates a multi-representation unit per chunk.

    Output layers:
    - raw_text: full context
    - summary: compressed meaning
    - category: stable high-level class
    - keywords: precise signal terms
    """

    _STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "also",
        "can",
        "could",
        "should",
        "would",
        "many",
        "more",
        "most",
        "only",
        "than",
        "very",
        "much",
        "across",
        "where",
        "when",
        "what",
        "which",
        "while",
        "whose",
        "their",
        "there",
        "these",
        "those",
        "into",
        "over",
        "under",
        "within",
        "without",
        "between",
        "because",
        "through",
        "about",
        "after",
        "before",
        "during",
        "other",
        "such",
        "each",
        "both",
        "same",
        "every",
        "being",
        "using",
        "used",
        "user",
        "users",
        "page",
        "pages",
        "phase",
        "phases",
        "section",
        "sections",
        "team",
        "teams",
        "model",
        "models",
        "system",
        "systems",
        "industrial",
        "intelligence",
        "ai",
    }

    _VERBISH = {
        "become",
        "build",
        "built",
        "create",
        "created",
        "creates",
        "creating",
        "deliver",
        "delivers",
        "driven",
        "improve",
        "improves",
        "improving",
        "know",
        "knows",
        "make",
        "makes",
        "making",
        "move",
        "moves",
        "moving",
        "provide",
        "provides",
        "support",
        "supports",
        "use",
        "used",
        "using",
    }

    _CATEGORY_RULES = {
        "Reliability & Trust": {
            "accuracy",
            "factual",
            "grounding",
            "hallucination",
            "reliable",
            "trust",
            "verifiable",
        },
        "Manufacturing Operations": {
            "factory",
            "maintenance",
            "manufacturing",
            "msmes",
            "operations",
            "quality",
            "supply",
            "uptime",
        },
        "Governance & Compliance": {
            "audit",
            "compliance",
            "governance",
            "policy",
            "privacy",
            "regulatory",
            "safety",
            "security",
        },
        "Implementation & Architecture": {
            "architecture",
            "chunking",
            "evaluation",
            "pipeline",
            "retrieval",
            "vector",
            "workflow",
        },
        "Adoption & Economics": {
            "adoption",
            "cost",
            "economics",
            "roi",
            "strategy",
            "training",
            "workforce",
        },
    }

    _DOMAIN_PRIORITY = [
        "accuracy",
        "adoption",
        "architecture",
        "auditability",
        "compliance",
        "determinism",
        "evaluation",
        "factory",
        "factual",
        "governance",
        "grounding",
        "hallucination",
        "maintenance",
        "manufacturing",
        "msmes",
        "pipeline",
        "privacy",
        "quality",
        "reliability",
        "retrieval",
        "safety",
        "security",
        "supply",
        "trust",
        "vectorization",
        "workflow",
    ]

    def __init__(self, config: PyramidConfig | None = None) -> None:
        self.config = config or PyramidConfig()

    def build(self, chunks: List[Dict[str, object]]) -> List[Dict[str, object]]:
        """Build layered representations for all chunks."""
        units: List[Dict[str, object]] = []
        for chunk in chunks:
            raw_text = str(chunk["text"])
            summary = self._summarize(raw_text)
            keywords = self._extract_keywords(raw_text)
            category = self._categorize(summary, keywords)

            units.append(
                {
                    "chunk_id": int(chunk["chunk_id"]),
                    "raw_text": raw_text,
                    "summary": summary,
                    "category": category,
                    "keywords": keywords,
                    "metadata": {
                        "word_count": int(chunk.get("word_count", 0)),
                        "start_sentence_index": int(chunk.get("start_sentence_index", 0)),
                        "end_sentence_index": int(chunk.get("end_sentence_index", 0)),
                    },
                }
            )
        return units

    def _summarize(self, text: str) -> str:
        """Heuristic summary using first + last sentence to preserve topic and intent."""
        sentences = split_sentences(text)
        if not sentences:
            return ""
        substantive = [sentence.strip() for sentence in sentences if len(sentence.split()) >= 8]
        if not substantive:
            substantive = [sentence.strip() for sentence in sentences if sentence.strip()]

        if len(substantive) == 1:
            return substantive[0]

        return f"{substantive[0]} {substantive[-1]}"

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract concise, domain-focused keywords without external NLP dependencies."""
        tokens = [self._normalize_token(token) for token in text.split()]
        filtered = [
            token
            for token in tokens
            if token
            and len(token) >= 4
            and token not in self._STOPWORDS
            and token not in self._VERBISH
            and token.isalpha()
        ]

        if not filtered:
            return []

        counts = Counter(filtered)
        selected: List[str] = []

        for term in self._DOMAIN_PRIORITY:
            if term in counts:
                selected.append(term)
            if len(selected) >= self.config.max_keywords:
                return selected

        for term, _ in counts.most_common():
            if counts[term] < 2:
                continue
            if term not in selected:
                selected.append(term)
            if len(selected) >= self.config.max_keywords:
                break

        if len(selected) < self.config.max_keywords:
            for term, _ in counts.most_common():
                if term not in selected:
                    selected.append(term)
                if len(selected) >= self.config.max_keywords:
                    break

        return selected

    def _categorize(self, summary: str, keywords: List[str]) -> str:
        """Assign one stable, limited category based on layer signals."""
        signal = f"{summary.lower()} {' '.join(keywords)}"
        scores = {category: 0 for category in self._CATEGORY_RULES}

        for category, terms in self._CATEGORY_RULES.items():
            scores[category] = sum(1 for term in terms if term in signal)

        best_category = max(scores, key=scores.get)
        if scores[best_category] == 0:
            return "Implementation & Architecture"
        return best_category

    @staticmethod
    def _normalize_token(token: str) -> str:
        return "".join(ch.lower() for ch in token if ch.isalpha())
