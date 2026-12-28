"""Real-corpus integration tests for persisted FAISS retrieval."""

from pathlib import Path

import numpy as np
import pytest

from multilingual_rag.retrieval.corpus import load_corpus
from multilingual_rag.retrieval.faiss_index import (
    build_faiss_index,
    load_faiss_index,
    save_faiss_index,
    search_faiss,
)
from multilingual_rag.retrieval.search import search_corpus


def _run_real_corpus_integration(
    scope: str,
    required_paths: tuple[Path, ...],
    tmp_path: Path,
) -> None:
    """Compare persisted FAISS and NumPy retrieval on every corpus vector."""

    missing_paths = [
        path for path in required_paths
        if not Path(path).is_file()
    ]

    if missing_paths:
        pytest.skip(
            f"{scope} corpus artifacts are unavailable locally"
        )

    corpus = load_corpus(scope)

    # Preserve the original vectors so the complete workflow can be checked
    # for accidental mutation.
    source_vectors = corpus.vectors.copy()

    loaded = build_faiss_index(corpus)

    # Each scope gets its own temporary output directory.
    output_directory = tmp_path / f"faiss-{scope}"

    save_faiss_index(
        loaded,
        output_directory,
    )

    # Search using the independently reloaded index, not the in-memory one.
    reloaded = load_faiss_index(
        output_directory,
        corpus,
    )

    corpus_size = len(corpus.chunk_ids)

    assert corpus_size > 0, "Real corpus must contain vectors."

    corpus_chunk_ids = set(corpus.chunk_ids)

    for query_vector in source_vectors:
        query_embedding = query_vector.reshape(1, -1)
        faiss_results = search_faiss(
            reloaded,
            query_embedding,
            k=corpus_size,
        )

        numpy_results = search_corpus(
            corpus,
            query_embedding,
            k=corpus_size,
        )

        faiss_ids = [
            result.chunk_id for result in faiss_results
        ]
        numpy_ids = [
            result.chunk_id for result in numpy_results
        ]

        # Compare the complete ordered result sequences. Matching order
        # means each chunk has the same rank in both retrieval systems.
        same_order = faiss_ids == numpy_ids

        faiss_scores = [
            result.score for result in faiss_results
        ]
        numpy_scores = [
            result.score for result in numpy_results
        ]

        score_differences = [
            abs(faiss_score - numpy_score)
            for faiss_score, numpy_score in zip(
                faiss_scores,
                numpy_scores,
            )
        ]

        largest_score_difference = max(
            score_differences,
            default=0.0,
        )

        # A real-data ordering difference must not be hidden by a relaxed
        # tolerance or tie-handling rule. Stop and report only aggregate
        # diagnostics, without exposing chunk IDs or text.
        if not same_order:
            mismatch_count = (
                sum(
                    faiss_id != numpy_id
                    for faiss_id, numpy_id in zip(
                        faiss_ids,
                        numpy_ids,
                    )
                )
                + abs(len(faiss_ids) - len(numpy_ids))
            )

            pytest.fail(
                f"{scope}: order mismatch count={mismatch_count}; "
                f"largest score difference="
                f"{largest_score_difference:.12g}"
            )

        scores_match = (
            len(faiss_scores) == corpus_size
            and len(numpy_scores) == corpus_size
            and all(
                difference <= 1e-6
                for difference in score_differences
            )
        )
        assert scores_match, (
            f"{scope}: FAISS and NumPy scores differ beyond tolerance."
        )

        results_belong_to_corpus = all(
            result.chunk_id in corpus_chunk_ids
            for result in (*faiss_results, *numpy_results)
        )
        assert results_belong_to_corpus, (
            f"{scope}: retrieval returned a result outside the loaded corpus."
        )

        vectors_unchanged = (
            np.array_equal(corpus.vectors, source_vectors)
            and np.array_equal(reloaded.corpus.vectors, source_vectors)
        )
        assert vectors_unchanged, (
            f"{scope}: source corpus vectors changed during integration test."
        )


def test_faiss_public_real_corpus(tmp_path: Path) -> None:
    """Test public-scope FAISS persistence and exhaustive retrieval."""

    from multilingual_rag.embeddings.encode_public_corpus import (
        EMBEDDINGS_PATH,
        MANIFEST_PATH,
        PUBLIC_CHUNKS_PATH,
    )

    _run_real_corpus_integration(
        scope="public",
        required_paths=(
            PUBLIC_CHUNKS_PATH,
            EMBEDDINGS_PATH,
            MANIFEST_PATH,
        ),
        tmp_path=tmp_path,
    )


def test_faiss_full_real_corpus(tmp_path: Path) -> None:
    """Test local full-scope FAISS persistence and exhaustive retrieval."""

    from multilingual_rag.embeddings.encode_corpus import (
        CHUNKS_PATH,
        EMBEDDINGS_PATH,
        MANIFEST_PATH,
    )

    _run_real_corpus_integration(
        scope="full",
        required_paths=(
            CHUNKS_PATH,
            EMBEDDINGS_PATH,
            MANIFEST_PATH,
        ),
        tmp_path=tmp_path,
    )
