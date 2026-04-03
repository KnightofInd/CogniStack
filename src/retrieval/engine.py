"""Phase 4: weighted retrieval across raw/summary/keyword layers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from sklearn.metrics.pairwise import cosine_similarity

from src.utils.vectorization import MultiLayerTfidfEncoder


@dataclass(frozen=True)
class RetrievalWeights:
    """Weights used to combine layer-level similarities."""

    raw: float = 0.5
    summary: float = 0.3
    keywords: float = 0.2

    def normalized(self) -> Dict[str, float]:
        total = self.raw + self.summary + self.keywords
        if total <= 0:
            raise ValueError("Sum of retrieval weights must be > 0")
        return {
            "raw": self.raw / total,
            "summary": self.summary / total,
            "keywords": self.keywords / total,
        }


class WeightedMultiLayerRetriever:
    """Combines independent layer similarities into one explainable rank score."""

    _LAYERS = ("raw", "summary", "keywords")

    def __init__(
        self,
        pyramid_units: List[Dict[str, object]],
        encoder: MultiLayerTfidfEncoder,
        weights: RetrievalWeights | None = None,
    ) -> None:
        self.weights = (weights or RetrievalWeights()).normalized()
        self.encoder = encoder

        self._unit_by_chunk_id: Dict[int, Dict[str, object]] = {
            int(unit["chunk_id"]): unit for unit in pyramid_units
        }
        self._ordered_chunk_ids: List[int] = (
            encoder.chunk_ids if encoder.chunk_ids else sorted(self._unit_by_chunk_id)
        )

    @classmethod
    def from_artifacts(
        cls,
        pyramid_path: Path,
        encoding_dir: Path,
        weights: RetrievalWeights | None = None,
    ) -> "WeightedMultiLayerRetriever":
        pyramid_units = json.loads(pyramid_path.read_text(encoding="utf-8"))
        encoder = MultiLayerTfidfEncoder.load(encoding_dir)
        return cls(pyramid_units=pyramid_units, encoder=encoder, weights=weights)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        """Return ranked chunks with combined and per-layer similarity scores."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        query_vectors = self.encoder.transform_query(query)

        raw_scores = self._layer_scores("raw", query_vectors["raw"])
        summary_scores = self._layer_scores("summary", query_vectors["summary"])
        keyword_scores = self._layer_scores("keywords", query_vectors["keywords"])

        calibrated = {
            "raw": self._calibrate(raw_scores),
            "summary": self._calibrate(summary_scores),
            "keywords": self._calibrate(keyword_scores),
        }

        ranked: List[Dict[str, object]] = []
        for index, chunk_id in enumerate(self._ordered_chunk_ids):
            combined_score = (
                self.weights["raw"] * calibrated["raw"][index]
                + self.weights["summary"] * calibrated["summary"][index]
                + self.weights["keywords"] * calibrated["keywords"][index]
            )

            unit = self._unit_by_chunk_id.get(chunk_id, {})
            summary = str(unit.get("summary", "")).strip()

            ranked.append(
                {
                    "chunk_id": chunk_id,
                    "combined_score": round(float(combined_score), 6),
                    "layer_scores": {
                        "raw": round(float(calibrated["raw"][index]), 6),
                        "summary": round(float(calibrated["summary"][index]), 6),
                        "keywords": round(float(calibrated["keywords"][index]), 6),
                    },
                    "category": unit.get("category", ""),
                    "keywords": unit.get("keywords", []),
                    "summary": summary,
                    "why": self._explain(calibrated, index),
                }
            )

        ranked.sort(key=lambda item: item["combined_score"], reverse=True)
        return ranked[: min(top_k, len(ranked))]

    def _layer_scores(self, layer: str, query_vector) -> List[float]:
        matrix = self.encoder.matrices[layer]
        similarities = cosine_similarity(query_vector, matrix).ravel()
        return [float(value) for value in similarities]

    @staticmethod
    def _calibrate(scores: List[float]) -> List[float]:
        """Calibrate each layer to [0, 1] so weighted fusion remains balanced."""
        if not scores:
            return []

        max_score = max(scores)
        if max_score <= 0:
            return [0.0 for _ in scores]
        return [score / max_score for score in scores]

    def _explain(self, calibrated: Dict[str, List[float]], index: int) -> str:
        contributions = {
            layer: self.weights[layer] * calibrated[layer][index] for layer in self._LAYERS
        }
        dominant_layer = max(contributions, key=contributions.get)
        return (
            "Selected by weighted fusion "
            f"(raw={contributions['raw']:.3f}, "
            f"summary={contributions['summary']:.3f}, "
            f"keywords={contributions['keywords']:.3f}); "
            f"dominant layer: {dominant_layer}."
        )
