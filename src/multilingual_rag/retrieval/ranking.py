"""Shared retrieval result and deterministic ranking utilities."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from multilingual_rag.embeddings.validation import NORM_ATOL
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata
from multilingual_rag.retrieval.corpus import LoadedCorpus


@dataclass(frozen=True)
class SearchResult:
    """A ranked corpus chunk with its provenance and similarity score."""

    chunk_id: str
    document_id: str
    page_number: int
    text: str = field(repr=False)
    score: float
    rank: int
    metadata: ChunkMetadata = field(repr=False)


def validate_query_and_k(
    corpus: LoadedCorpus,
    query_embedding: np.ndarray,
    k: int,
) -> np.ndarray:
    """Validate a corpus, query embedding, and top-K value.

    Return the normalized query embedding converted to float64.
    Validation order and error messages preserve the original
    NumPy retrieval behaviour.
    """

    if not isinstance(corpus, LoadedCorpus):
        raise ValueError("corpus must be a LoadedCorpus instance")

    if not isinstance(query_embedding, np.ndarray):
        raise ValueError("query_embedding must be a NumPy array")

    if query_embedding.shape != (1, corpus.vectors.shape[1]):
        raise ValueError(
            "query_embedding must have shape "
            f"(1, {corpus.vectors.shape[1]})"
        )

    if query_embedding.dtype != np.dtype(np.float32):
        raise ValueError("query_embedding must have dtype float32")

    if not np.isfinite(query_embedding).all():
        raise ValueError("query_embedding must contain only finite values")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    query_vector = query_embedding.astype(np.float64)
    query_norm = float(np.linalg.norm(query_vector))

    if abs(query_norm - 1.0) > NORM_ATOL:
        raise ValueError(
            "query_embedding must be L2-normalized "
            f"within tolerance {NORM_ATOL}"
        )

    return query_vector


def order_results(
    corpus: LoadedCorpus,
    scores: np.ndarray,
    k: int,
) -> list[SearchResult]:
    """Return deterministic top-K results with 1-based ranks.

    Results are ordered by descending score, with exact ties resolved
    by ascending chunk_id.
    """

    ranking = np.lexsort(
        (np.asarray(corpus.chunk_ids), -scores)
    )

    effective_k = min(k, len(corpus.chunk_ids))
    results = []

    for rank, index in enumerate(ranking[:effective_k], start=1):
        chunk_id = corpus.chunk_ids[int(index)]
        metadata = corpus.chunks_by_id[chunk_id]

        results.append(
            SearchResult(
                chunk_id=chunk_id,
                document_id=metadata.document_id,
                page_number=metadata.page_number,
                text=metadata.text,
                score=float(scores[index]),
                rank=rank,
                metadata=metadata,
            )
        )

    return results