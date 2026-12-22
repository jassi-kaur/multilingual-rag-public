
"""Slow, read-only integration test for existing real E5 artifacts."""

from pathlib import Path

import numpy as np
import pytest

from multilingual_rag.embeddings.artifacts import (
    load_verified_embedding_artifacts,
)
from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encode_public_corpus import (
    load_public_allowlist,
)
from multilingual_rag.embeddings.encoder import E5Encoder
from multilingual_rag.ingestion.metadata_storage import read_chunk_metadata
from multilingual_rag.embeddings.model import _local_snapshot_path
from multilingual_rag.embeddings.validation import (
    VECTOR_ATOL,
    VECTOR_RTOL,
    ranking_agreement,
    vectors_close,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FULL_CHUNKS_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "metadata" / "chunks.jsonl"
)
FULL_EMBEDDINGS_PATH = (
    PROJECT_ROOT / "artifacts" / "embeddings" / "full" / "embeddings.npy"
)
FULL_MANIFEST_PATH = (
    PROJECT_ROOT / "artifacts" / "embeddings" / "full" / "manifest.json"
)

PUBLIC_CHUNKS_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "embeddings"
    / "public"
    / "chunks.public.jsonl"
)
PUBLIC_EMBEDDINGS_PATH = (
    PROJECT_ROOT / "artifacts" / "embeddings" / "public" / "embeddings.npy"
)
PUBLIC_MANIFEST_PATH = (
    PROJECT_ROOT / "artifacts" / "embeddings" / "public" / "manifest.json"
)

ALLOWLIST_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "evaluation"
    / "public_document_allowlist.json"
)
SNAPSHOT_INTEGRITY_PATH = (
    PROJECT_ROOT / "docs" / "e5_snapshot_integrity.json"
)

SAMPLE_SIZE = 10
RANKING_K_VALUES = (1, 3, 5, 10)


def _skip_if_required_inputs_are_unavailable(config: E5Config) -> None:
    """Skip only when required local inputs are unavailable."""

    required_files = (
        FULL_CHUNKS_PATH,
        FULL_EMBEDDINGS_PATH,
        FULL_MANIFEST_PATH,
        PUBLIC_CHUNKS_PATH,
        PUBLIC_EMBEDDINGS_PATH,
        PUBLIC_MANIFEST_PATH,
        ALLOWLIST_PATH,
        SNAPSHOT_INTEGRITY_PATH,
    )

    missing = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        pytest.skip(
            "Required local integration-test inputs are unavailable: "
            + ", ".join(missing)
        )

    snapshot_path = _local_snapshot_path(config)

    if not snapshot_path.is_dir() or not (
        snapshot_path / "modules.json"
    ).is_file():
        pytest.skip("Exact pinned E5 model snapshot is unavailable locally")


@pytest.mark.slow
def test_existing_real_embedding_artifacts_and_reencoding():
    """Verify existing full/public artifacts and compare real E5 encodings."""

    config = E5Config()
    _skip_if_required_inputs_are_unavailable(config)

    # Load and validate canonical full-corpus metadata.
    full_chunks = read_chunk_metadata(FULL_CHUNKS_PATH)

    # Load the existing public chunks and validated allowlist.
    public_chunks = read_chunk_metadata(PUBLIC_CHUNKS_PATH)
    _, allowlist_documents = load_public_allowlist(ALLOWLIST_PATH)

    allowed_document_ids = {
        entry["document_id"] for entry in allowlist_documents
    }

    # Verify and load the existing full artifact set.
    full_vectors, full_chunk_ids, _ = load_verified_embedding_artifacts(
        scope="full",
        chunks_path=FULL_CHUNKS_PATH,
        embeddings_path=FULL_EMBEDDINGS_PATH,
        manifest_path=FULL_MANIFEST_PATH,
        expected_chunks=full_chunks,
        config=config,
        snapshot_integrity_path=SNAPSHOT_INTEGRITY_PATH,
        project_root=PROJECT_ROOT,
    )

    # Verify and load the existing public artifact set.
    public_vectors, public_chunk_ids, _ = load_verified_embedding_artifacts(
        scope="public",
        chunks_path=PUBLIC_CHUNKS_PATH,
        embeddings_path=PUBLIC_EMBEDDINGS_PATH,
        manifest_path=PUBLIC_MANIFEST_PATH,
        expected_chunks=public_chunks,
        config=config,
        snapshot_integrity_path=SNAPSHOT_INTEGRITY_PATH,
        allowed_document_ids=allowed_document_ids,
        allowlist_path=ALLOWLIST_PATH,
        project_root=PROJECT_ROOT,
        manifest_chunks_path=PUBLIC_CHUNKS_PATH,
        manifest_embeddings_path=PUBLIC_EMBEDDINGS_PATH,
    )

    # Confirm that loaded vectors are read-only and correctly aligned.
    assert not full_vectors.flags.writeable
    assert not public_vectors.flags.writeable

    assert full_chunk_ids == [
        chunk.chunk_id for chunk in full_chunks
    ]
    assert public_chunk_ids == [
        chunk.chunk_id for chunk in public_chunks
    ]

    # Compare public vectors with their corresponding full-scope rows.
    full_row_by_id = {
        chunk_id: row
        for row, chunk_id in enumerate(full_chunk_ids)
    }

    assert all(
        chunk_id in full_row_by_id for chunk_id in public_chunk_ids
    )

    corresponding_full_vectors = full_vectors[
        [full_row_by_id[chunk_id] for chunk_id in public_chunk_ids]
    ]

    assert vectors_close(
        public_vectors,
        corresponding_full_vectors,
        rtol=VECTOR_RTOL,
        atol=VECTOR_ATOL,
    )

    # Load the exact pinned model locally and re-encode a small public sample.
    encoder = E5Encoder(config)

    sample_count = min(SAMPLE_SIZE, len(public_chunks))
    sample_chunks = public_chunks[:sample_count]
    sample_texts = [chunk.text for chunk in sample_chunks]

    fresh_vectors = encoder.encode_passages(sample_texts)
    stored_sample_vectors = public_vectors[:sample_count]

    assert fresh_vectors.shape == stored_sample_vectors.shape
    assert vectors_close(
        fresh_vectors,
        stored_sample_vectors,
        rtol=VECTOR_RTOL,
        atol=VECTOR_ATOL,
    )

    # Compare similarity rankings using one fixed synthetic query.
    query_text = (
        "What are the main concepts and methods explained in this document?"
    )
    query_vector = encoder.encode_queries([query_text])[0]

    stored_scores = stored_sample_vectors @ query_vector
    fresh_scores = fresh_vectors @ query_vector

    agreements = ranking_agreement(
        stored_scores,
        fresh_scores,
        k_values=RANKING_K_VALUES,
    )

    for k in RANKING_K_VALUES:
        result = agreements[k]
        assert result["membership_agreement"]
        assert result["ordering_agreement"]
