
"""Public-only retrieval smoke tests."""

import numpy as np
import pytest

from multilingual_rag.embeddings.encode_public_corpus import (
    EMBEDDINGS_PATH,
    MANIFEST_PATH,
    PUBLIC_CHUNKS_PATH,
)
from multilingual_rag.retrieval.corpus import load_corpus
from multilingual_rag.retrieval.search import search_corpus


pytestmark = pytest.mark.skipif(
    not (
        EMBEDDINGS_PATH.is_file()
        and MANIFEST_PATH.is_file()
        and PUBLIC_CHUNKS_PATH.is_file()
    ),
    reason="Local public corpus artifacts are unavailable",
)


def test_public_corpus_retrieval_smoke():
    corpus = load_corpus(scope="public")

    original_vectors = corpus.vectors.copy()

    query_embedding = corpus.vectors[0:1].copy()

    results = search_corpus(
        corpus=corpus,
        query_embedding=query_embedding,
        k=5,
    )

    assert len(results) == 5

    public_chunk_ids = set(corpus.chunk_ids)

    assert all(
        result.chunk_id in public_chunk_ids
        for result in results
    )

    assert all(
        results[index].score >= results[index + 1].score
        for index in range(len(results) - 1)
    )

    assert all(
        result.metadata.chunk_id == result.chunk_id
        for result in results
    )

    assert results[0].chunk_id == corpus.chunk_ids[0]
    assert results[0].score == pytest.approx(1.0)

    assert not corpus.vectors.flags.writeable

    np.testing.assert_array_equal(
        corpus.vectors,
        original_vectors,
    )
