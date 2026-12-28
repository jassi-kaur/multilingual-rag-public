"""Synthetic tests for shared retrieval ranking."""

from types import MappingProxyType

import numpy as np
import pytest

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata
from multilingual_rag.retrieval.corpus import LoadedCorpus
from multilingual_rag.retrieval.ranking import (
    SearchResult,
    order_results,
)


def _make_chunk(index: int) -> ChunkMetadata:
    """Create valid synthetic chunk metadata."""

    document_id = f"doc_{'a' * 64}"
    text = f"Private synthetic ranking fixture text {index}"

    chunk_data = {
        "document_id": document_id,
        "source": "synthetic.pdf",
        "page_number": index + 1,
        "chunk_index": index,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
        "token_count": 8,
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
    """Create a small synthetic corpus for ranking tests."""

    chunks = tuple(_make_chunk(index) for index in range(3))

    vectors = np.zeros((3, 384), dtype=np.float32)
    vectors.setflags(write=False)

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    return LoadedCorpus(
        scope="full",
        vectors=vectors,
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        chunks_by_id=MappingProxyType(chunks_by_id),
        manifest=MappingProxyType({"scope": "full"}),
    )


def test_order_results_assigns_one_based_ranks(synthetic_corpus):
    scores = np.array([0.4, 0.9, 0.7], dtype=np.float64)

    results = order_results(
        corpus=synthetic_corpus,
        scores=scores,
        k=2,
    )

    assert [result.rank for result in results] == [1, 2]
    assert [result.chunk_id for result in results] == [
        synthetic_corpus.chunk_ids[1],
        synthetic_corpus.chunk_ids[2],
    ]


def test_order_results_respects_top_k(synthetic_corpus):
    scores = np.array([0.4, 0.9, 0.7], dtype=np.float64)

    results = order_results(
        corpus=synthetic_corpus,
        scores=scores,
        k=1,
    )

    assert len(results) == 1
    assert results[0].rank == 1


def test_search_result_fields_match_metadata(synthetic_corpus):
    scores = np.array([0.4, 0.9, 0.7], dtype=np.float64)

    results = order_results(
        corpus=synthetic_corpus,
        scores=scores,
        k=3,
    )

    assert all(isinstance(result, SearchResult) for result in results)

    for result in results:
        metadata = synthetic_corpus.chunks_by_id[result.chunk_id]

        assert result.document_id == metadata.document_id
        assert result.page_number == metadata.page_number
        assert result.text == metadata.text
        assert result.metadata is metadata


def test_search_result_repr_does_not_expose_text_or_metadata(
    synthetic_corpus,
):
    scores = np.array([0.4, 0.9, 0.7], dtype=np.float64)

    result = order_results(
        corpus=synthetic_corpus,
        scores=scores,
        k=1,
    )[0]

    representation = repr(result)

    assert result.text not in representation
    assert "metadata=" not in representation
    assert "Private synthetic ranking fixture text" not in representation