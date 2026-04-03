"""Phase 6: evaluation, failure analysis, and retrieval weight tuning."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Dict, List, Sequence

from src.retrieval.engine import RetrievalWeights, WeightedMultiLayerRetriever
from src.retrieval.query_handler import QueryHandlingConfig, QueryProcessor


@dataclass(frozen=True)
class EvaluationCase:
    """One benchmark query with expected retrieval behavior."""

    case_id: str
    query_type: str
    query: str
    expected_chunk_ids: Sequence[int] = ()
    expected_categories: Sequence[str] = ()
    expected_keywords: Sequence[str] = ()


DEFAULT_EVALUATION_CASES: List[EvaluationCase] = [
    EvaluationCase(
        case_id="F1",
        query_type="factual",
        query="What is the hallucination liability in industrial AI?",
        expected_chunk_ids=(1, 7),
        expected_categories=("Reliability & Trust", "Manufacturing Operations"),
        expected_keywords=("hallucination", "factual", "reliability"),
    ),
    EvaluationCase(
        case_id="F2",
        query_type="factual",
        query="Why do MSMEs need trust-first intelligence?",
        expected_chunk_ids=(1, 6, 7),
        expected_categories=("Manufacturing Operations", "Reliability & Trust"),
        expected_keywords=("msmes", "trust", "reliability"),
    ),
    EvaluationCase(
        case_id="F3",
        query_type="factual",
        query="How does local execution help privacy and control?",
        expected_chunk_ids=(3, 6),
        expected_categories=("Governance & Compliance", "Manufacturing Operations"),
        expected_keywords=("privacy", "governance", "security"),
    ),
    EvaluationCase(
        case_id="C1",
        query_type="conceptual",
        query="Why is scaling not enough without grounding?",
        expected_chunk_ids=(1, 7),
        expected_categories=("Reliability & Trust", "Manufacturing Operations"),
        expected_keywords=("grounding", "factual", "trust"),
    ),
    EvaluationCase(
        case_id="C2",
        query_type="conceptual",
        query="How should governance improve AI adoption in factories?",
        expected_chunk_ids=(5, 6),
        expected_categories=("Governance & Compliance", "Manufacturing Operations"),
        expected_keywords=("governance", "adoption", "factory"),
    ),
    EvaluationCase(
        case_id="C3",
        query_type="conceptual",
        query="Why is deterministic behavior critical for industrial AI?",
        expected_chunk_ids=(4, 5),
        expected_categories=("Implementation & Architecture",),
        expected_keywords=("determinism", "evaluation", "pipeline"),
    ),
    EvaluationCase(
        case_id="K1",
        query_type="keyword",
        query="retrieval pipeline weighted scoring",
        expected_chunk_ids=(4, 7),
        expected_categories=("Implementation & Architecture",),
        expected_keywords=("retrieval", "pipeline", "weighted"),
    ),
    EvaluationCase(
        case_id="K2",
        query_type="keyword",
        query="compliance safety audit privacy",
        expected_chunk_ids=(3, 5, 6),
        expected_categories=("Governance & Compliance",),
        expected_keywords=("compliance", "privacy", "safety"),
    ),
    EvaluationCase(
        case_id="K3",
        query_type="keyword",
        query="maintenance quality msmes reliability",
        expected_chunk_ids=(1, 2, 3, 6),
        expected_categories=("Manufacturing Operations",),
        expected_keywords=("maintenance", "quality", "msmes", "reliability"),
    ),
]


class RetrievalEvaluator:
    """Runs benchmark cases and reports quality/failure signals."""

    def __init__(
        self,
        retriever: WeightedMultiLayerRetriever,
        query_processor: QueryProcessor,
        top_k: int = 3,
    ) -> None:
        self.retriever = retriever
        self.query_processor = query_processor
        self.top_k = top_k

    def evaluate_cases(self, cases: Sequence[EvaluationCase]) -> Dict[str, object]:
        reports: List[Dict[str, object]] = []
        for case in cases:
            query_info = self.query_processor.process(case.query)
            results = self.retriever.search(str(query_info["retrieval_query"]), top_k=self.top_k)
            reports.append(self._evaluate_one(case, query_info, results))

        overall_score = mean(report["score"] for report in reports) if reports else 0.0
        failure_cases = [
            {
                "case_id": report["case_id"],
                "query_type": report["query_type"],
                "score": report["score"],
                "issues": report["issues"],
            }
            for report in reports
            if report["score"] < 0.55
        ]

        by_type: Dict[str, List[float]] = {}
        for report in reports:
            by_type.setdefault(report["query_type"], []).append(report["score"])

        type_scores = {
            query_type: round(mean(scores), 6) for query_type, scores in by_type.items()
        }

        return {
            "overall_score": round(overall_score, 6),
            "case_count": len(reports),
            "type_scores": type_scores,
            "failure_count": len(failure_cases),
            "failures": failure_cases,
            "cases": reports,
        }

    def _evaluate_one(
        self,
        case: EvaluationCase,
        query_info: Dict[str, object],
        results: List[Dict[str, object]],
    ) -> Dict[str, object]:
        expected_chunk_ids = {int(chunk_id) for chunk_id in case.expected_chunk_ids}
        expected_categories = {category for category in case.expected_categories}
        expected_keywords = {keyword for keyword in case.expected_keywords}

        top_result = results[0] if results else None
        top_chunk_id = int(top_result["chunk_id"]) if top_result else None
        result_chunk_ids = [int(item["chunk_id"]) for item in results]

        top_category = str(top_result.get("category", "")) if top_result else ""
        result_categories = [str(item.get("category", "")) for item in results]

        top_keywords = set(str(term) for term in (top_result.get("keywords", []) if top_result else []))

        top1_chunk_hit = bool(expected_chunk_ids and top_chunk_id in expected_chunk_ids)
        any_chunk_hit = bool(expected_chunk_ids.intersection(result_chunk_ids))

        top1_category_hit = bool(expected_categories and top_category in expected_categories)
        any_category_hit = bool(expected_categories.intersection(result_categories))

        keyword_overlap = expected_keywords.intersection(top_keywords)
        keyword_overlap_ratio = (
            len(keyword_overlap) / len(expected_keywords) if expected_keywords else 0.0
        )

        chunk_signal = self._score_signal(
            has_expectation=bool(expected_chunk_ids),
            top_hit=top1_chunk_hit,
            any_hit=any_chunk_hit,
        )
        category_signal = self._score_signal(
            has_expectation=bool(expected_categories),
            top_hit=top1_category_hit,
            any_hit=any_category_hit,
        )
        keyword_signal = keyword_overlap_ratio if expected_keywords else 0.5

        total_score = (0.4 * chunk_signal) + (0.3 * category_signal) + (0.3 * keyword_signal)

        issues: List[str] = []
        if bool(expected_chunk_ids) and not any_chunk_hit:
            issues.append("expected chunk not retrieved in top-k")
        if bool(expected_categories) and not any_category_hit:
            issues.append("expected category missing in top-k")
        if bool(expected_keywords) and keyword_overlap_ratio < 0.34:
            issues.append("low keyword overlap on top result")

        return {
            "case_id": case.case_id,
            "query_type": case.query_type,
            "query": case.query,
            "processed_query": query_info,
            "expected": {
                "chunk_ids": list(expected_chunk_ids),
                "categories": list(expected_categories),
                "keywords": list(expected_keywords),
            },
            "top_result": top_result,
            "metrics": {
                "top1_chunk_hit": top1_chunk_hit,
                "any_chunk_hit": any_chunk_hit,
                "top1_category_hit": top1_category_hit,
                "any_category_hit": any_category_hit,
                "keyword_overlap_ratio": round(keyword_overlap_ratio, 6),
            },
            "score": round(total_score, 6),
            "issues": issues,
        }

    @staticmethod
    def _score_signal(has_expectation: bool, top_hit: bool, any_hit: bool) -> float:
        if not has_expectation:
            return 0.5
        if top_hit:
            return 1.0
        if any_hit:
            return 0.65
        return 0.0


class WeightTuner:
    """Searches for better layer weights using evaluation cases."""

    def __init__(
        self,
        pyramid_path,
        encoding_dir,
        cases: Sequence[EvaluationCase],
        top_k: int,
        enable_expansion: bool,
    ) -> None:
        self.pyramid_path = pyramid_path
        self.encoding_dir = encoding_dir
        self.cases = cases
        self.top_k = top_k
        self.enable_expansion = enable_expansion

    def tune(self, candidates: Sequence[RetrievalWeights]) -> Dict[str, object]:
        rankings: List[Dict[str, object]] = []

        for candidate in candidates:
            retriever = WeightedMultiLayerRetriever.from_artifacts(
                pyramid_path=self.pyramid_path,
                encoding_dir=self.encoding_dir,
                weights=candidate,
            )
            processor = QueryProcessor(
                QueryHandlingConfig(enable_expansion=self.enable_expansion),
            )
            evaluator = RetrievalEvaluator(retriever, processor, top_k=self.top_k)
            report = evaluator.evaluate_cases(self.cases)

            rankings.append(
                {
                    "weights": candidate.normalized(),
                    "overall_score": report["overall_score"],
                    "failure_count": report["failure_count"],
                    "type_scores": report["type_scores"],
                }
            )

        rankings.sort(
            key=lambda item: (item["overall_score"], -item["failure_count"]),
            reverse=True,
        )

        best = rankings[0] if rankings else {
            "weights": RetrievalWeights().normalized(),
            "overall_score": 0.0,
            "failure_count": 0,
            "type_scores": {},
        }
        return {
            "best": best,
            "rankings": rankings,
        }

    @staticmethod
    def generate_candidates(step: float = 0.1, min_weight: float = 0.1) -> List[RetrievalWeights]:
        """Create normalized candidate weights across the simplex."""
        if step <= 0 or step >= 1:
            raise ValueError("step must be between 0 and 1")
        if min_weight < 0 or min_weight >= 1:
            raise ValueError("min_weight must be between 0 and 1")

        candidates: List[RetrievalWeights] = []
        scaled_step = int(round(step * 100))
        scaled_min = int(round(min_weight * 100))

        for raw in range(scaled_min, 101, scaled_step):
            for summary in range(scaled_min, 101 - raw, scaled_step):
                keywords = 100 - raw - summary
                if keywords < scaled_min:
                    continue
                candidates.append(
                    RetrievalWeights(
                        raw=raw / 100.0,
                        summary=summary / 100.0,
                        keywords=keywords / 100.0,
                    )
                )

        return candidates
