"""Single-flow CLI for running CogniStack end-to-end."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, List

from src.ingestion import ChunkConfig, SlidingWindowChunker
from src.pyramid import KnowledgePyramidBuilder, PyramidConfig
from src.retrieval import (
    DEFAULT_EVALUATION_CASES,
    QueryHandlingConfig,
    QueryProcessor,
    RetrievalEvaluator,
    RetrievalWeights,
    WeightTuner,
    WeightedMultiLayerRetriever,
)
from src.utils.vectorization import EncodingConfig, MultiLayerTfidfEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete CogniStack pipeline (Phases 1-6) in one command.",
    )
    parser.add_argument("input_path", type=Path, help="Path to source .txt document")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))

    parser.add_argument("--target-words", type=int, default=700)
    parser.add_argument("--min-words", type=int, default=500)
    parser.add_argument("--max-words", type=int, default=1000)
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    parser.add_argument("--max-keywords", type=int, default=12)

    parser.add_argument(
        "--query",
        type=str,
        default="How can AI reduce hallucination risk in MSMEs?",
        help="Query used for retrieval demo stage",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--disable-expansion", action="store_true")

    parser.add_argument("--raw-weight", type=float, default=0.5)
    parser.add_argument("--summary-weight", type=float, default=0.3)
    parser.add_argument("--keyword-weight", type=float, default=0.2)

    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--tune-weights", action="store_true")
    parser.add_argument("--tuning-step", type=float, default=0.1)
    parser.add_argument("--min-weight", type=float, default=0.1)
    return parser.parse_args()


def stage(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"[ {title} ]")
    print("=" * 78)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = output_dir / "chunks.json"
    pyramid_path = output_dir / "pyramid.json"
    encoding_dir = output_dir / "encoding"
    retrieval_path = output_dir / "flow_retrieval_results.json"
    eval_path = output_dir / "flow_evaluation_report.json"
    summary_path = output_dir / "flow_summary.json"

    stage("Phase 1 - Ingestion")
    input_text = args.input_path.read_text(encoding="utf-8")
    chunker = SlidingWindowChunker(
        ChunkConfig(
            target_words=args.target_words,
            min_words=args.min_words,
            max_words=args.max_words,
            overlap_ratio=args.overlap_ratio,
        )
    )
    chunks = chunker.chunk_document(input_text)
    save_json(chunks, chunks_path)
    print(f"Chunks created: {len(chunks)}")
    print(f"Saved: {chunks_path}")

    stage("Phase 2 - Knowledge Pyramid")
    pyramid_builder = KnowledgePyramidBuilder(PyramidConfig(max_keywords=args.max_keywords))
    units = pyramid_builder.build(chunks)
    save_json(units, pyramid_path)
    print(f"Pyramid units: {len(units)}")
    print(f"Saved: {pyramid_path}")

    stage("Phase 3 - TF-IDF Encoding")
    encoder = MultiLayerTfidfEncoder(EncodingConfig())
    encoder.fit(units)
    encoder.save(encoding_dir)
    for layer, stats in encoder.stats().items():
        print(f"{layer:>8}: docs={stats['documents']}, features={stats['features']}")
    print(f"Saved: {encoding_dir}")

    stage("Phase 4 + 5 - Retrieval")
    weights = RetrievalWeights(
        raw=args.raw_weight,
        summary=args.summary_weight,
        keywords=args.keyword_weight,
    )

    evaluation_payload: dict[str, Any] | None = None
    tuned_payload: dict[str, Any] | None = None

    if not args.skip_evaluation:
        stage("Phase 6 - Evaluation")
        enable_expansion = not args.disable_expansion
        if args.tune_weights:
            tuner = WeightTuner(
                pyramid_path=pyramid_path,
                encoding_dir=encoding_dir,
                cases=DEFAULT_EVALUATION_CASES,
                top_k=args.top_k,
                enable_expansion=enable_expansion,
            )
            candidates = WeightTuner.generate_candidates(
                step=args.tuning_step,
                min_weight=args.min_weight,
            )
            tuned_payload = tuner.tune(candidates)
            best = tuned_payload["best"]["weights"]
            weights = RetrievalWeights(
                raw=float(best["raw"]),
                summary=float(best["summary"]),
                keywords=float(best["keywords"]),
            )
            print(f"Tuned best weights: {weights.normalized()}")

        retriever_eval = WeightedMultiLayerRetriever.from_artifacts(
            pyramid_path=pyramid_path,
            encoding_dir=encoding_dir,
            weights=weights,
        )
        processor_eval = QueryProcessor(
            QueryHandlingConfig(enable_expansion=not args.disable_expansion),
        )
        evaluator = RetrievalEvaluator(retriever_eval, processor_eval, top_k=args.top_k)
        report = evaluator.evaluate_cases(DEFAULT_EVALUATION_CASES)

        evaluation_payload = {
            "weights": weights.normalized(),
            "settings": {
                "top_k": args.top_k,
                "enable_expansion": not args.disable_expansion,
                "case_count": len(DEFAULT_EVALUATION_CASES),
            },
            "evaluation": report,
            "cases": [asdict(case) for case in DEFAULT_EVALUATION_CASES],
        }
        if tuned_payload is not None:
            evaluation_payload["tuning"] = {
                "best": tuned_payload["best"],
                "top_5": tuned_payload["rankings"][:5],
                "candidate_count": len(tuned_payload["rankings"]),
            }
        save_json(evaluation_payload, eval_path)

        print(f"Overall score: {report['overall_score']:.4f}")
        print(f"Type scores: {report['type_scores']}")
        print(f"Failures: {report['failure_count']} / {report['case_count']}")
        print(f"Saved: {eval_path}")

    retriever = WeightedMultiLayerRetriever.from_artifacts(
        pyramid_path=pyramid_path,
        encoding_dir=encoding_dir,
        weights=weights,
    )
    processor = QueryProcessor(QueryHandlingConfig(enable_expansion=not args.disable_expansion))
    query_info = processor.process(args.query)
    retrieval_results = retriever.search(str(query_info["retrieval_query"]), top_k=args.top_k)

    retrieval_payload = {
        "weights": weights.normalized(),
        "query": query_info,
        "results": retrieval_results,
    }
    save_json(retrieval_payload, retrieval_path)

    print(f"Query: {query_info['original_query']}")
    print(f"Retrieved: {len(retrieval_results)} results")
    if retrieval_results:
        best = retrieval_results[0]
        print(
            f"Top result: chunk={best['chunk_id']} score={best['combined_score']:.4f} "
            f"category={best['category']}"
        )
    print(f"Saved: {retrieval_path}")

    stage("Pipeline Summary")
    summary = {
        "input": str(args.input_path),
        "output_dir": str(output_dir),
        "artifacts": {
            "chunks": str(chunks_path),
            "pyramid": str(pyramid_path),
            "encoding_dir": str(encoding_dir),
            "retrieval": str(retrieval_path),
            "evaluation": str(eval_path) if evaluation_payload is not None else None,
        },
        "weights_used": weights.normalized(),
    }
    save_json(summary, summary_path)
    print(f"Saved: {summary_path}")
    print("Done: full single-flow run completed.")


if __name__ == "__main__":
    main()
