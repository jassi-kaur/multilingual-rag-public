
"""Aggregate comparison of NumPy and FAISS retrieval rankings."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encoder import E5Encoder
from multilingual_rag.retrieval.corpus import LoadedCorpus, load_corpus
from multilingual_rag.retrieval.faiss_index import (
    LoadedFaissIndex,
    load_faiss_index,
    search_faiss,
)
from multilingual_rag.retrieval.search import search_corpus


TOP_K_VALUES = (1, 3, 5, 10)
MAX_SCORE_DIFFERENCE = 1e-6

RANDOM_SEED = 42
RANDOM_QUERY_COUNT = 1000

ENGLISH_QUESTIONS = (
    "How can people build healthy daily habits?",
    "What factors influence effective communication?",
    "Why is access to clean water important?",
    "How do plants adapt to changing environments?",
    "What are common ways to reduce household energy use?",
)

HINDI_QUESTIONS = (
    "लोग स्वस्थ दैनिक आदतें कैसे बना सकते हैं?",
    "प्रभावी संचार को कौन से कारक प्रभावित करते हैं?",
    "स्वच्छ पानी तक पहुँच क्यों महत्वपूर्ण है?",
    "पौधे बदलते पर्यावरण के अनुसार कैसे ढलते हैं?",
    "घर में ऊर्जा की खपत कम करने के सामान्य तरीके क्या हैं?",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _validate_results(
    results: list[Any],
    expected_count: int,
) -> tuple[dict[str, float], list[str]]:
    """Validate results and return ID-keyed scores and ordered IDs."""

    if len(results) != expected_count:
        raise ValueError("Search returned an incomplete ranking")

    scores: dict[str, float] = {}
    ranking: list[str] = []

    for result in results:
        chunk_id = result.chunk_id
        score = float(result.score)

        if chunk_id in scores:
            raise ValueError("Search returned duplicate chunk IDs")

        if not np.isfinite(score):
            raise ValueError("Search returned a non-finite score")

        scores[chunk_id] = score
        ranking.append(chunk_id)

    return scores, ranking


def _adjacent_score_metrics(
    scores: dict[str, float],
) -> tuple[int, float | None]:
    """Count adjacent exact ties and find the smallest nonzero gap."""

    ordered_scores = np.sort(
        np.asarray(list(scores.values()), dtype=np.float64)
    )[::-1]

    differences = np.abs(np.diff(ordered_scores))

    exact_ties = int(np.count_nonzero(differences == 0.0))
    nonzero_gaps = differences[differences > 0.0]

    smallest_gap = (
        float(np.min(nonzero_gaps))
        if nonzero_gaps.size
        else None
    )

    return exact_ties, smallest_gap


def _classify_mismatch(
    numpy_ranking: list[str],
    faiss_ranking: list[str],
    numpy_scores: dict[str, float],
    near_tie_threshold: float,
) -> str:
    """Classify a ranking mismatch using every inverted pair."""

    numpy_positions = {
        chunk_id: position
        for position, chunk_id in enumerate(numpy_ranking)
    }

    faiss_positions = {
        chunk_id: position
        for position, chunk_id in enumerate(faiss_ranking)
    }

    for first_id, second_id in combinations(numpy_ranking, 2):
        numpy_order = (
            numpy_positions[first_id] < numpy_positions[second_id]
        )
        faiss_order = (
            faiss_positions[first_id] < faiss_positions[second_id]
        )

        if numpy_order != faiss_order:
            gap = abs(
                numpy_scores[first_id] - numpy_scores[second_id]
            )

            if gap > near_tie_threshold:
                return "genuine"

    return "numerical"


def compare_backends(
    corpus: LoadedCorpus,
    loaded_faiss: LoadedFaissIndex,
    query_vectors: np.ndarray,
) -> dict[str, Any]:
    """Compare complete NumPy and FAISS rankings using aggregate metrics.

    No chunk identifiers, document text, or individual search results
    are included in the returned report.
    """

    if not isinstance(corpus, LoadedCorpus):
        raise ValueError("corpus must be a LoadedCorpus instance")

    if not isinstance(loaded_faiss, LoadedFaissIndex):
        raise ValueError(
            "loaded_faiss must be a LoadedFaissIndex instance"
        )

    if loaded_faiss.corpus is not corpus:
        raise ValueError(
            "FAISS index must reference the supplied corpus"
        )

    if not isinstance(query_vectors, np.ndarray):
        raise ValueError("query_vectors must be a NumPy array")

    if query_vectors.ndim != 2:
        raise ValueError("query_vectors must be a 2-D array")

    if query_vectors.dtype != np.dtype(np.float32):
        raise ValueError("query_vectors must have dtype float32")

    if query_vectors.shape[0] == 0:
        raise ValueError("query_vectors must not be empty")

    if query_vectors.shape[1] != corpus.vectors.shape[1]:
        raise ValueError(
            "query vector dimension must match corpus dimension"
        )

    if not np.isfinite(query_vectors).all():
        raise ValueError("query_vectors must contain only finite values")

    if len(corpus.chunk_ids) == 0:
        raise ValueError("corpus must not be empty")

    if loaded_faiss.index.ntotal != len(corpus.chunk_ids):
        raise ValueError(
            "FAISS index vector count does not match corpus"
        )

    corpus_size = len(corpus.chunk_ids)

    absolute_differences: list[float] = []
    query_comparisons: list[dict[str, Any]] = []

    total_exact_ties = 0
    smallest_adjacent_gap: float | None = None

    for query_vector in query_vectors:
        query = np.ascontiguousarray(
            query_vector.reshape(1, -1),
            dtype=np.float32,
        )

        numpy_results = search_corpus(
            corpus=corpus,
            query_embedding=query,
            k=corpus_size,
        )

        faiss_results = search_faiss(
            loaded=loaded_faiss,
            query_embedding=query,
            k=corpus_size,
        )

        numpy_scores, numpy_ranking = _validate_results(
            numpy_results,
            corpus_size,
        )

        faiss_scores, faiss_ranking = _validate_results(
            faiss_results,
            corpus_size,
        )

        if set(numpy_scores) != set(faiss_scores):
            raise ValueError(
                "Backends returned different corpus membership"
            )

        differences = [
            abs(numpy_scores[chunk_id] - faiss_scores[chunk_id])
            for chunk_id in numpy_scores
        ]

        absolute_differences.extend(differences)

        exact_ties, smallest_gap = _adjacent_score_metrics(
            numpy_scores
        )

        total_exact_ties += exact_ties

        if smallest_gap is not None:
            if (
                smallest_adjacent_gap is None
                or smallest_gap < smallest_adjacent_gap
            ):
                smallest_adjacent_gap = smallest_gap

        full_match = numpy_ranking == faiss_ranking

        top_k_metrics: dict[str, dict[str, int | float]] = {}

        for k in TOP_K_VALUES:
            effective_k = min(k, corpus_size)

            numpy_top = numpy_ranking[:effective_k]
            faiss_top = faiss_ranking[:effective_k]

            same_set = set(numpy_top) == set(faiss_top)
            same_order = numpy_top == faiss_top

            key = str(k)

            if key not in top_k_metrics:
                top_k_metrics[key] = {
                    "same_set_count": 0,
                    "same_order_count": 0,
                }

            top_k_metrics[key]["same_set_count"] = int(same_set)
            top_k_metrics[key]["same_order_count"] = int(same_order)

        query_comparisons.append(
            {
                "full_ranking_agreement": full_match,
                "top_k": top_k_metrics,
                "numpy_ranking": numpy_ranking,
                "faiss_ranking": faiss_ranking,
                "numpy_scores": numpy_scores,
            }
        )

    largest_difference = max(absolute_differences)
    mean_difference = float(np.mean(absolute_differences))

    near_tie_threshold = 2.0 * min(
        largest_difference,
        MAX_SCORE_DIFFERENCE,
    )

    full_agreement_count = 0
    numerical_mismatches = 0
    genuine_mismatches = 0

    aggregate_top_k = {
        str(k): {
            "same_set_count": 0,
            "same_order_count": 0,
        }
        for k in TOP_K_VALUES
    }

    for comparison in query_comparisons:
        if comparison["full_ranking_agreement"]:
            full_agreement_count += 1
        else:
            classification = _classify_mismatch(
                comparison["numpy_ranking"],
                comparison["faiss_ranking"],
                comparison["numpy_scores"],
                near_tie_threshold,
            )

            if classification == "numerical":
                numerical_mismatches += 1
            else:
                genuine_mismatches += 1

        for k in TOP_K_VALUES:
            key = str(k)

            aggregate_top_k[key]["same_set_count"] += (
                comparison["top_k"][key]["same_set_count"]
            )

            aggregate_top_k[key]["same_order_count"] += (
                comparison["top_k"][key]["same_order_count"]
            )

    query_count = len(query_comparisons)

    for metrics in aggregate_top_k.values():
        metrics["same_set_rate"] = (
            metrics["same_set_count"] / query_count
        )
        metrics["same_order_rate"] = (
            metrics["same_order_count"] / query_count
        )

    passed = (
        largest_difference <= MAX_SCORE_DIFFERENCE
        and genuine_mismatches == 0
    )

    return {
        "query_count": query_count,
        "largest_absolute_score_difference": largest_difference,
        "mean_absolute_score_difference": mean_difference,
        "max_allowed_score_difference": MAX_SCORE_DIFFERENCE,
        "near_tie_threshold": near_tie_threshold,
        "passed": passed,
        "full_ranking_agreement": {
            "count": full_agreement_count,
            "rate": full_agreement_count / query_count,
        },
        "top_k_agreement": aggregate_top_k,
        "exact_adjacent_tie_count": total_exact_ties,
        "smallest_nonzero_adjacent_score_gap": smallest_adjacent_gap,
        "ranking_mismatches": {
            "total": numerical_mismatches + genuine_mismatches,
            "numerical": numerical_mismatches,
            "genuine": genuine_mismatches,
        },
    }


def _make_random_unit_vectors(
    count: int,
    dimension: int,
    seed: int,
) -> np.ndarray:
    """Create reproducible float32 vectors with unit L2 norms."""

    generator = np.random.default_rng(seed)

    vectors = generator.standard_normal(
        size=(count, dimension),
        dtype=np.float32,
    )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("Unable to normalize generated random vectors")

    vectors /= norms

    return np.ascontiguousarray(vectors, dtype=np.float32)


def _environment_details() -> dict[str, str]:
    """Return runtime versions for reproducibility."""

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": str(getattr(faiss, "__version__", "unknown")),
        "platform": platform.platform(),
    }


def _print_summary(
    query_set_name: str,
    result: dict[str, Any],
) -> None:
    """Print aggregate metrics without exposing query or chunk details."""

    status = "PASS" if result["passed"] else "FAIL"

    print(
        f"{query_set_name}: {status} | "
        f"queries={result['query_count']} | "
        f"full-ranking agreement="
        f"{result['full_ranking_agreement']['rate']:.4f} | "
        f"largest score difference="
        f"{result['largest_absolute_score_difference']:.8g}"
    )


def run_evaluation(
    scope: str,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all three comparisons and write an aggregate-only JSON report.

    The FAISS index must already exist. This function never builds or
    modifies an index.
    """

    if scope not in ("public", "full"):
        raise ValueError("scope must be either 'public' or 'full'")

    corpus = load_corpus(scope)

    index_directory = PROJECT_ROOT / "artifacts" / "faiss" / scope

    loaded_faiss = load_faiss_index(
        index_directory,
        corpus,
    )

    # The stored corpus vectors are already normalized E5 embeddings.
    stored_vector_results = compare_backends(
        corpus,
        loaded_faiss,
        query_vectors=np.ascontiguousarray(
            corpus.vectors,
            dtype=np.float32,
        ),
    )

    random_vectors = _make_random_unit_vectors(
        count=RANDOM_QUERY_COUNT,
        dimension=corpus.vectors.shape[1],
        seed=RANDOM_SEED,
    )

    random_vector_results = compare_backends(
        corpus,
        loaded_faiss,
        query_vectors=random_vectors,
    )

    # E5Encoder applies the configured query prefix and normalization.
    # E5Config enforces the pinned model and local-only loading.
    encoder = E5Encoder(E5Config())

    generic_questions = [
        *ENGLISH_QUESTIONS,
        *HINDI_QUESTIONS,
    ]

    question_vectors = encoder.encode_queries(generic_questions)

    question_results = compare_backends(
        corpus,
        loaded_faiss,
        query_vectors=np.ascontiguousarray(
            question_vectors,
            dtype=np.float32,
        ),
    )

    query_sets = {
        "stored_corpus_vectors": stored_vector_results,
        "random_unit_vectors": random_vector_results,
        "generic_english_hindi_questions": question_results,
    }

    overall_passed = all(
        result["passed"]
        for result in query_sets.values()
    )

    report = {
        "stage": "3.7",
        "scope": scope,
        "random_seed": RANDOM_SEED,
        "environment": _environment_details(),
        "query_sets": query_sets,
        "overall_passed": overall_passed,
    }

    if report_path is None:
        output_path = (
            PROJECT_ROOT
            / "artifacts"
            / "diagnostics"
            / f"stage3_7_{scope}.json"
        )
    else:
        output_path = Path(report_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    for query_set_name, result in query_sets.items():
        _print_summary(query_set_name, result)

    print(f"Overall: {'PASS' if overall_passed else 'FAIL'}")
    print(f"Report: {output_path}")

    return report


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare NumPy and persisted FAISS retrieval backends "
            "using aggregate diagnostics."
        )
    )

    parser.add_argument(
        "--scope",
        choices=("public", "full"),
        required=True,
        help="Corpus and existing FAISS index scope.",
    )

    args = parser.parse_args(argv)

    try:
        report = run_evaluation(args.scope)
    except Exception as exc:
        print(
            f"ERROR: Backend comparison could not complete: {exc}",
            file=sys.stderr,
        )
        return 1

    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
