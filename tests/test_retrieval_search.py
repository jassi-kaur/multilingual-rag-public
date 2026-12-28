
"""Synthetic tests for exact NumPy-based retrieval."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata
from multilingual_rag.retrieval.corpus import LoadedCorpus
from multilingual_rag.retrieval.search import SearchResult, search_corpus


def _make_chunk(index: int) -> ChunkMetadata:
    """Create valid synthetic chunk metadata."""

    document_id = f"doc_{'a' * 64}"
    text = f"Synthetic retrieval fixture chunk {index}"

    chunk_data = {
        "document_id": document_id,
        "source": "synthetic.pdf",
        "page_number": 1,
        "chunk_index": index,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
        "token_count": 6,
        "page_diagnostics": {
            "classification": "TEXT",
            "character_count": 100,
            "low_text": False,
            "contains_images": False,
            "ocr_candidate": False,
            "review_recommended": False,
        },
    }

    chunk_data["chunk_id"] = generate_chunk_id(
        document_id,
        chunk_data,
    )

    return ChunkMetadata.model_validate(chunk_data)


@pytest.fixture
def synthetic_corpus() -> LoadedCorpus:
    """Create a small verified-shape synthetic retrieval corpus."""

    vectors = np.zeros((4, 384), dtype=np.float32)

    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 2] = 1.0
    vectors[3, 3] = 1.0

    chunks = tuple(_make_chunk(index) for index in range(4))

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    vectors.setflags(write=False)

    return LoadedCorpus(
        scope="full",
        vectors=vectors,
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        chunks_by_id=MappingProxyType(chunks_by_id),
        manifest=MappingProxyType({"scope": "full"}),
    )


def test_synthetic_corpus_fixture(synthetic_corpus):
    assert isinstance(synthetic_corpus, LoadedCorpus)
    assert synthetic_corpus.scope == "full"
    assert synthetic_corpus.vectors.shape == (4, 384)
    assert synthetic_corpus.vectors.dtype == np.float32
    assert len(synthetic_corpus.chunk_ids) == 4
    assert len(synthetic_corpus.chunks_by_id) == 4
    assert not synthetic_corpus.vectors.flags.writeable
    assert synthetic_corpus.chunk_ids == tuple(
        synthetic_corpus.chunks_by_id.keys()
    )


def test_search_returns_most_similar_chunk(synthetic_corpus):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = search_corpus(
        corpus=synthetic_corpus,
        query_embedding=query,
        k=1,
    )

    assert len(results) == 1
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk_id == synthetic_corpus.chunk_ids[0]
    assert results[0].score == pytest.approx(1.0)
    assert results[0].metadata is synthetic_corpus.chunks_by_id[
        results[0].chunk_id
    ]


def test_search_orders_results_by_score_not_row_order(synthetic_corpus):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 2] = 0.8
    query[0, 1] = 0.6

    results = search_corpus(
        synthetic_corpus,
        query,
        k=2,
    )

    expected_ids = [
        synthetic_corpus.chunk_ids[2],
        synthetic_corpus.chunk_ids[1],
    ]
    expected_scores = [0.8, 0.6]

    assert [result.chunk_id for result in results] == expected_ids
    assert [result.score for result in results] == pytest.approx(
        expected_scores
    )


@pytest.mark.parametrize(
    ("k", "expected_count"),
    [
        (1, 1),
        (3, 3),
        (5, 4),
        (10, 4),
    ],
)
def test_search_respects_top_k(
    synthetic_corpus,
    k,
    expected_count,
):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = search_corpus(
        synthetic_corpus,
        query,
        k=k,
    )

    assert len(results) == expected_count


def test_search_breaks_ties_by_chunk_id(synthetic_corpus):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    descending_chunk_ids = tuple(
    sorted(synthetic_corpus.chunk_ids, reverse=True)
    )
    
    corpus_with_descending_ids = replace(
        synthetic_corpus,
        chunk_ids=descending_chunk_ids,
    )

    results = search_corpus(
        corpus_with_descending_ids,
        query,
        k=4,
    )

    tied_results = results[1:]

    tied_ids = [result.chunk_id for result in tied_results]

    assert tied_ids == sorted(tied_ids)
    assert all(
        result.score == pytest.approx(0.0)
        for result in tied_results
    )


def test_search_rejects_non_numpy_query(synthetic_corpus):
    with pytest.raises(ValueError, match="NumPy array"):
        search_corpus(synthetic_corpus, [1.0] * 384)


@pytest.mark.parametrize(
    "query",
    [
        np.zeros(384, dtype=np.float32),
        np.zeros((1, 383), dtype=np.float32),
        np.zeros((2, 384), dtype=np.float32),
    ],
)
def test_search_rejects_invalid_query_shape(
    synthetic_corpus,
    query,
):
    with pytest.raises(ValueError, match="shape"):
        search_corpus(synthetic_corpus, query)


def test_search_rejects_wrong_query_dtype(synthetic_corpus):
    query = np.zeros((1, 384), dtype=np.float64)
    query[0, 0] = 1.0

    with pytest.raises(ValueError, match="float32"):
        search_corpus(synthetic_corpus, query)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_search_rejects_non_finite_query(
    synthetic_corpus,
    invalid_value,
):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        search_corpus(synthetic_corpus, query)


@pytest.mark.parametrize(
    "query",
    [
        np.zeros((1, 384), dtype=np.float32),
        np.full((1, 384), 2.0, dtype=np.float32),
    ],
)
def test_search_rejects_non_normalized_query(
    synthetic_corpus,
    query,
):
    with pytest.raises(ValueError, match="L2-normalized"):
        search_corpus(synthetic_corpus, query)


@pytest.mark.parametrize(
    "invalid_k",
    [
        0,
        -1,
        1.5,
        True,
        False,
        "5",
        None,
    ],
)
def test_search_rejects_invalid_k(
    synthetic_corpus,
    invalid_k,
):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    with pytest.raises(ValueError, match="positive integer"):
        search_corpus(
            synthetic_corpus,
            query,
            k=invalid_k,
        )


def test_search_rejects_invalid_corpus():
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    with pytest.raises(ValueError, match="LoadedCorpus"):
        search_corpus(
            corpus=None,
            query_embedding=query,
        )


def test_search_does_not_modify_query_or_corpus(
    synthetic_corpus,
):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    original_query = query.copy()
    original_vectors = synthetic_corpus.vectors.copy()

    search_corpus(
        synthetic_corpus,
        query,
        k=3,
    )

    np.testing.assert_array_equal(query, original_query)

    np.testing.assert_array_equal(
        synthetic_corpus.vectors,
        original_vectors,
    )


def test_search_result_is_immutable(synthetic_corpus):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    result = search_corpus(
        synthetic_corpus,
        query,
        k=1,
    )[0]

    with pytest.raises(AttributeError):
        result.score = 0.5
