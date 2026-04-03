"""CLI runner for Phase 6 evaluation and tuning."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, List

from src.retrieval import (
    DEFAULT_EVALUATION_CASES,
    EvaluationCase,
    QueryHandlingConfig,
    QueryProcessor,
    RetrievalEvaluator,
    RetrievalWeights,
    WeightTuner,
    WeightedMultiLayerRetriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 6 evaluation and retrieval weight tuning.")
    parser.add_argument("--pyramid", type=Path, default=Path("output/pyramid.json"))
    parser.add_argument("--encoding-dir", type=Path, default=Path("output/encoding"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--raw-weight", type=float, default=0.5)
    parser.add_argument("--summary-weight", type=float, default=0.3)
    parser.add_argument("--keyword-weight", type=float, default=0.2)
    parser.add_argument("--disable-expansion", action="store_true")
    parser.add_argument("--cases", type=Path, default=None, help="Optional JSON benchmark cases")
    parser.add_argument("--tune-weights", action="store_true")
    parser.add_argument("--tuning-step", type=float, default=0.1)
    parser.add_argument("--min-weight", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("output/phase6_report.json"))
    return parser.parse_args()


def load_cases(path: Path | None) -> List[EvaluationCase]:
    if path is None:
        return list(DEFAULT_EVALUATION_CASES)

    rows = json.loads(path.read_text(encoding="utf-8"))
    cases: List[EvaluationCase] = []
    for row in rows:
        cases.append(
            EvaluationCase(
                case_id=str(row["case_id"]),
                query_type=str(row["query_type"]),
                query=str(row["query"]),
                expected_chunk_ids=tuple(int(value) for value in row.get("expected_chunk_ids", [])),
                expected_categories=tuple(str(value) for value in row.get("expected_categories", [])),
                expected_keywords=tuple(str(value) for value in row.get("expected_keywords", [])),
            )
        )
    return cases


def main() -> None:
    args = parse_args()
    cases = load_cases(args.cases)
    enable_expansion = not args.disable_expansion

    tuned = None
    if args.tune_weights:
        tuner = WeightTuner(
            pyramid_path=args.pyramid,
            encoding_dir=args.encoding_dir,
            cases=cases,
            top_k=args.top_k,
            enable_expansion=enable_expansion,
        )
        candidates = WeightTuner.generate_candidates(
            step=args.tuning_step,
            min_weight=args.min_weight,
        )
        tuned = tuner.tune(candidates)
        best_weights = tuned["best"]["weights"]
        weights = RetrievalWeights(
            raw=float(best_weights["raw"]),
            summary=float(best_weights["summary"]),
            keywords=float(best_weights["keywords"]),
        )
    else:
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
    processor = QueryProcessor(QueryHandlingConfig(enable_expansion=enable_expansion))
    evaluator = RetrievalEvaluator(retriever, processor, top_k=args.top_k)
    report = evaluator.evaluate_cases(cases)

    payload: dict[str, Any] = {
        "weights": weights.normalized(),
        "settings": {
            "top_k": args.top_k,
            "enable_expansion": enable_expansion,
            "case_source": str(args.cases) if args.cases else "default",
            "case_count": len(cases),
        },
        "evaluation": report,
        "cases": [asdict(case) for case in cases],
    }
    if tuned is not None:
        payload["tuning"] = {
            "best": tuned["best"],
            "top_5": tuned["rankings"][:5],
            "candidate_count": len(tuned["rankings"]),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Phase 6 evaluation complete")
    print(f"Weights: {weights.normalized()}")
    print(f"Overall score: {report['overall_score']:.4f}")
    print(f"Failure cases: {report['failure_count']} / {report['case_count']}")
    print(f"Type scores: {report['type_scores']}")
    if tuned is not None:
        print(f"Tuned best score: {tuned['best']['overall_score']:.4f}")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
