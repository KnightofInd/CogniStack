"""Phase 3: multi-layer TF-IDF encoding utilities."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class LayerVectorConfig:
    """Layer-specific vectorizer tuning options."""

    min_df: int = 1
    max_df: float = 0.95
    ngram_min: int = 1
    ngram_max: int = 2


@dataclass(frozen=True)
class EncodingConfig:
    """Configuration for all Phase 3 vector spaces."""

    raw: LayerVectorConfig = LayerVectorConfig(min_df=2, max_df=0.95, ngram_min=1, ngram_max=2)
    summary: LayerVectorConfig = LayerVectorConfig(min_df=1, max_df=0.95, ngram_min=1, ngram_max=2)
    keywords: LayerVectorConfig = LayerVectorConfig(min_df=1, max_df=1.0, ngram_min=1, ngram_max=1)


class MultiLayerTfidfEncoder:
    """Builds and stores independent TF-IDF spaces for raw/summary/keywords."""

    _LAYERS = ("raw", "summary", "keywords")

    def __init__(self, config: EncodingConfig | None = None) -> None:
        self.config = config or EncodingConfig()
        self.vectorizers: Dict[str, TfidfVectorizer] = {}
        self.matrices: Dict[str, sparse.csr_matrix] = {}
        self.chunk_ids: List[int] = []

    def fit(self, pyramid_units: List[Dict[str, object]]) -> None:
        """Fit all layer vectorizers once and persist matrices in memory."""
        if not pyramid_units:
            raise ValueError("pyramid_units cannot be empty")

        self.chunk_ids = [int(unit["chunk_id"]) for unit in pyramid_units]

        corpora = {
            "raw": [str(unit["raw_text"]) for unit in pyramid_units],
            "summary": [str(unit["summary"]) for unit in pyramid_units],
            "keywords": [" ".join(unit.get("keywords", [])) for unit in pyramid_units],
        }

        for layer in self._LAYERS:
            vectorizer = self._build_vectorizer(layer)
            matrix = vectorizer.fit_transform(corpora[layer])

            self.vectorizers[layer] = vectorizer
            self.matrices[layer] = matrix.tocsr()

    def transform_query(self, query: str) -> Dict[str, sparse.csr_matrix]:
        """Transform a query with all fitted vector spaces."""
        if not self.vectorizers:
            raise RuntimeError("Encoder is not fitted. Call fit() or load() first.")

        query_text = (query or "").strip()
        if not query_text:
            query_text = "empty"

        return {
            "raw": self.vectorizers["raw"].transform([query_text]).tocsr(),
            "summary": self.vectorizers["summary"].transform([query_text]).tocsr(),
            "keywords": self.vectorizers["keywords"].transform([query_text]).tocsr(),
        }

    def save(self, output_dir: Path) -> None:
        """Save fitted vectorizers, matrices, and metadata for reuse."""
        if not self.vectorizers or not self.matrices:
            raise RuntimeError("Cannot save before fit().")

        output_dir.mkdir(parents=True, exist_ok=True)

        for layer in self._LAYERS:
            sparse.save_npz(output_dir / f"{layer}_matrix.npz", self.matrices[layer])

        with (output_dir / "vectorizers.pkl").open("wb") as file:
            pickle.dump(self.vectorizers, file)

        metadata = {
            "chunk_ids": self.chunk_ids,
            "layers": {
                layer: {
                    "shape": list(self.matrices[layer].shape),
                    "vocabulary_size": len(self.vectorizers[layer].vocabulary_),
                }
                for layer in self._LAYERS
            },
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, artifacts_dir: Path) -> "MultiLayerTfidfEncoder":
        """Load a previously fitted encoder from artifacts."""
        encoder = cls()

        with (artifacts_dir / "vectorizers.pkl").open("rb") as file:
            encoder.vectorizers = pickle.load(file)

        for layer in cls._LAYERS:
            encoder.matrices[layer] = sparse.load_npz(artifacts_dir / f"{layer}_matrix.npz").tocsr()

        metadata_path = artifacts_dir / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            encoder.chunk_ids = [int(chunk_id) for chunk_id in metadata.get("chunk_ids", [])]

        return encoder

    def stats(self) -> Dict[str, Dict[str, int]]:
        """Return compact layer statistics for reporting and checks."""
        if not self.vectorizers or not self.matrices:
            raise RuntimeError("Encoder is not fitted.")

        return {
            layer: {
                "documents": int(self.matrices[layer].shape[0]),
                "features": int(self.matrices[layer].shape[1]),
            }
            for layer in self._LAYERS
        }

    def _build_vectorizer(self, layer: str) -> TfidfVectorizer:
        layer_config = getattr(self.config, layer)
        return TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            min_df=layer_config.min_df,
            max_df=layer_config.max_df,
            ngram_range=(layer_config.ngram_min, layer_config.ngram_max),
            norm="l2",
            sublinear_tf=True,
        )
