"""CLI runner for Phase 5 query handling + retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.retrieval import (
    QueryHandlingConfig,
    QueryProcessor,
    RetrievalWeights,
    WeightedMultiLayerRetriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 5 query handling before weighted retrieval.")
    parser.add_argument("query", type=str, help="User query")
    parser.add_argument("--pyramid", type=Path, default=Path("output/pyramid.json"))
    parser.add_argument("--encoding-dir", type=Path, default=Path("output/encoding"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--raw-weight", type=float, default=0.5)
    parser.add_argument("--summary-weight", type=float, default=0.3)
    parser.add_argument("--keyword-weight", type=float, default=0.2)
    parser.add_argument("--disable-expansion", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output/phase5_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    processor = QueryProcessor(
        QueryHandlingConfig(enable_expansion=not args.disable_expansion),
    )
    query_info = processor.process(args.query)

    retriever = WeightedMultiLayerRetriever.from_artifacts(
        pyramid_path=args.pyramid,
        encoding_dir=args.encoding_dir,
        weights=RetrievalWeights(
            raw=args.raw_weight,
            summary=args.summary_weight,
            keywords=args.keyword_weight,
        ),
    )
    results = retriever.search(str(query_info["retrieval_query"]), top_k=args.top_k)

    print(f"Original query: {query_info['original_query']}")
    print(f"Normalized query: {query_info['normalized_query']}")
    print(f"Expansion terms: {query_info['expansion_terms']}")
    print(f"Retrieval query: {query_info['retrieval_query']}")
    print(f"Retrieved {len(results)} results")

    for rank, result in enumerate(results, start=1):
        print(
            f"#{rank} chunk={result['chunk_id']} "
            f"score={result['combined_score']:.4f} "
            f"category={result['category']}"
        )
        print(f"   why: {result['why']}")

    payload: dict[str, Any] = {
        "query": query_info,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
