"""Exact NumPy-based retrieval for verified multilingual E5 corpora."""

from __future__ import annotations

import numpy as np

from multilingual_rag.retrieval.corpus import LoadedCorpus
from multilingual_rag.retrieval.ranking import (
    SearchResult,
    order_results,
    validate_query_and_k,
)


def search_corpus(
    corpus: LoadedCorpus,
    query_embedding: np.ndarray,
    k: int = 5,
) -> list[SearchResult]:
    """Return the exact top-K corpus chunks for one query embedding.

    Corpus and query vectors are expected to be L2-normalized.
    Similarities are calculated using float64 dot products.

    Higher scores rank first. Exact ties are resolved by ascending
    chunk_id to ensure deterministic results.
    """

    query_vector = validate_query_and_k(
        corpus=corpus,
        query_embedding=query_embedding,
        k=k,
    )

    corpus_vectors = corpus.vectors.astype(np.float64)

    scores = corpus_vectors @ query_vector[0]

    return order_results(
        corpus=corpus,
        scores=scores,
        k=k,
    )