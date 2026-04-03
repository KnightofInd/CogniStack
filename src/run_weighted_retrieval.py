"""CLI runner for Phase 4 weighted multi-layer retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.retrieval import RetrievalWeights, WeightedMultiLayerRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 weighted retrieval query.")
    parser.add_argument("query", type=str, help="User query to retrieve relevant chunks")
    parser.add_argument("--pyramid", type=Path, default=Path("output/pyramid.json"))
    parser.add_argument("--encoding-dir", type=Path, default=Path("output/encoding"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--raw-weight", type=float, default=0.5)
    parser.add_argument("--summary-weight", type=float, default=0.3)
    parser.add_argument("--keyword-weight", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = RetrievalWeights(
        raw=args.raw_weight,
        summary=args.summary_weight,
        keywords=args.keyword_weight,
    )

    retriever = WeightedMultiLayerRetriever.from_artifacts(
        pyramid_path=args.pyramid,
        encoding_dir=args.encoding_dir,
        weights=weights,
    )

    results = retriever.search(args.query, top_k=args.top_k)

    print(f"Query: {args.query}")
    print(f"Retrieved {len(results)} results")
    for rank, result in enumerate(results, start=1):
        summary_preview = str(result["summary"]).replace("\n", " ")[:160]
        print(
            f"#{rank} chunk={result['chunk_id']} "
            f"score={result['combined_score']:.4f} "
            f"layer_scores={result['layer_scores']} "
            f"category={result['category']}"
        )
        print(f"   why: {result['why']}")
        print(f"   summary: {summary_preview}")

    if args.output is not None:
        payload: dict[str, Any] = {
            "query": args.query,
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
