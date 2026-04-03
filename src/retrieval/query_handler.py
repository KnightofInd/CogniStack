"""Phase 5: query normalization and lightweight expansion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class QueryHandlingConfig:
    """Configuration for query preprocessing behavior."""

    enable_expansion: bool = True


class QueryProcessor:
    """Prepare user queries for robust retrieval matching."""

    _TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

    _CANONICAL_TOKENS: Dict[str, str] = {
        "deterministic": "determinism",
        "deterministically": "determinism",
        "reproducible": "determinism",
        "repeatable": "repeatability",
        "repeatably": "repeatability",
        "factories": "factory",
        "operations": "operation",
        "workflows": "workflow",
        "pipelines": "pipeline",
        "models": "model",
        "systems": "system",
    }

    _EXPANSIONS: Dict[str, List[str]] = {
        "ai": ["artificial intelligence", "machine intelligence"],
        "llm": ["large language model"],
        "llms": ["large language models"],
        "msme": ["micro small medium enterprise"],
        "msmes": ["micro small medium enterprises"],
        "roi": ["return on investment"],
        "sop": ["standard operating procedure"],
        "sops": ["standard operating procedures"],
        "adoption": ["integration", "workflow", "incremental embedding", "deployment roadmap"],
        "trust": ["reliability", "verifiable"],
        "hallucination": ["factual error", "grounded response"],
        "safety": ["compliance", "risk control"],
        "determinism": ["deterministic behavior", "repeatability", "reproducible pipeline"],
        "repeatability": ["determinism", "reliable process"],
        "critical": ["high stakes", "risk sensitive"],
        "architecture": ["pipeline", "system design", "implementation"],
        "pipeline": ["retrieval pipeline", "evaluation pipeline", "determinism"],
        "evaluation": ["benchmark", "failure analysis", "tuning"],
        "governance": [
            "policy",
            "compliance",
            "auditability",
            "responsible deployment",
            "access control",
            "vendor evaluation",
            "traceability",
        ],
        "factory": ["plant floor", "shop floor", "manufacturing operation"],
    }

    _INTENT_EMPHASIS: Dict[str, int] = {
        "governance": 3,
        "compliance": 3,
        "determinism": 3,
        "pipeline": 2,
        "evaluation": 2,
        "hallucination": 3,
        "safety": 2,
        "privacy": 2,
        "adoption": 2,
    }

    def __init__(self, config: QueryHandlingConfig | None = None) -> None:
        self.config = config or QueryHandlingConfig()

    def process(self, query: str) -> Dict[str, object]:
        """Return normalized and expanded forms used by retrieval."""
        normalized = self._normalize(query)
        emphasis_terms = self._emphasize(normalized)
        expansion_terms = self._expand(normalized) if self.config.enable_expansion else []
        retrieval_query = self._compose_retrieval_query(normalized, expansion_terms, emphasis_terms)

        return {
            "original_query": query,
            "normalized_query": normalized,
            "expansion_terms": expansion_terms,
            "emphasis_terms": emphasis_terms,
            "retrieval_query": retrieval_query,
        }

    def _normalize(self, query: str) -> str:
        raw_tokens = self._TOKEN_RE.findall((query or "").lower())
        canonical_tokens = [self._CANONICAL_TOKENS.get(token, token) for token in raw_tokens]
        return " ".join(canonical_tokens).strip()

    def _expand(self, normalized_query: str) -> List[str]:
        if not normalized_query:
            return []

        tokens = normalized_query.split()
        expansions: List[str] = []
        for token in tokens:
            expansions.extend(self._EXPANSIONS.get(token, []))

        # Preserve deterministic order while removing duplicates.
        seen = set()
        unique = []
        for item in expansions:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        return unique

    def _emphasize(self, normalized_query: str) -> List[str]:
        if not normalized_query:
            return []

        emphasis: List[str] = []
        for token in normalized_query.split():
            repeats = self._INTENT_EMPHASIS.get(token, 0)
            if repeats <= 0:
                continue
            emphasis.extend([token] * repeats)
        return emphasis

    @staticmethod
    def _compose_retrieval_query(
        normalized_query: str,
        expansion_terms: List[str],
        emphasis_terms: List[str],
    ) -> str:
        if not normalized_query and not expansion_terms and not emphasis_terms:
            return "empty"
        if not expansion_terms and not emphasis_terms:
            return normalized_query or "empty"
        payload = " ".join(
            part
            for part in [normalized_query, " ".join(expansion_terms), " ".join(emphasis_terms)]
            if part
        )
        return payload.strip()
