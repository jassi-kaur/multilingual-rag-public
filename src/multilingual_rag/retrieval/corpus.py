
"""Load verified full or public retrieval corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping

import numpy as np

from multilingual_rag.embeddings.artifacts import (
    load_verified_embedding_artifacts,
)
from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encode_corpus import (
    CHUNKS_PATH as FULL_CHUNKS_PATH,
    EMBEDDINGS_PATH as FULL_EMBEDDINGS_PATH,
    MANIFEST_PATH as FULL_MANIFEST_PATH,
)
from multilingual_rag.embeddings.encode_public_corpus import (
    ALLOWLIST_PATH,
    EMBEDDINGS_PATH as PUBLIC_EMBEDDINGS_PATH,
    MANIFEST_PATH as PUBLIC_MANIFEST_PATH,
    PUBLIC_CHUNKS_PATH,
    load_public_allowlist,
)
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata
from multilingual_rag.ingestion.metadata_storage import read_chunk_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SNAPSHOT_INTEGRITY_PATH = (
    PROJECT_ROOT / "docs" / "e5_snapshot_integrity.json"
)


Scope = Literal["full", "public"]


@dataclass(frozen=True)
class LoadedCorpus:
    """Verified corpus data prepared for retrieval."""

    scope: Scope
    vectors: np.ndarray
    chunk_ids: tuple[str, ...]
    chunks_by_id: Mapping[str, ChunkMetadata]
    manifest: Mapping[str, Any]


def load_corpus(scope: Scope = "full") -> LoadedCorpus:
    """Load and verify a full or public retrieval corpus.

    Metadata order must match the verified embedding-vector order.
    Public scope is restricted by the approved document allowlist.
    """

    if scope not in ("full", "public"):
        raise ValueError("Scope must be either 'full' or 'public'")

    config = E5Config()

    if scope == "full":
        chunks_path = FULL_CHUNKS_PATH
        embeddings_path = FULL_EMBEDDINGS_PATH
        manifest_path = FULL_MANIFEST_PATH

        allowed_document_ids = None
        allowlist_path = None

    else:
        chunks_path = PUBLIC_CHUNKS_PATH
        embeddings_path = PUBLIC_EMBEDDINGS_PATH
        manifest_path = PUBLIC_MANIFEST_PATH

        _, allowlist_documents = load_public_allowlist(
            ALLOWLIST_PATH
        )

        allowed_document_ids = {
            entry["document_id"]
            for entry in allowlist_documents
        }
        allowlist_path = ALLOWLIST_PATH

    if not chunks_path.is_file():
        raise FileNotFoundError(
            "The selected corpus metadata is unavailable"
        )

    chunks = read_chunk_metadata(chunks_path)

    if not chunks:
        raise ValueError("The selected corpus contains no chunks")

    vectors, verified_chunk_ids, manifest = (
    load_verified_embedding_artifacts(
        scope=scope,
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        expected_chunks=chunks,
        config=config,
        snapshot_integrity_path=SNAPSHOT_INTEGRITY_PATH,
        allowed_document_ids=allowed_document_ids,
        allowlist_path=allowlist_path,
        project_root=PROJECT_ROOT,
        manifest_chunks_path=chunks_path,
        manifest_embeddings_path=embeddings_path,
    )
)

    metadata_chunk_ids = tuple(
        chunk.chunk_id for chunk in chunks
    )

    if metadata_chunk_ids != tuple(verified_chunk_ids):
        raise ValueError(
            "Metadata order does not match verified embedding order"
        )

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    if len(chunks_by_id) != len(chunks):
        raise ValueError("Corpus contains duplicate chunk IDs")

    return LoadedCorpus(
        scope=scope,
        vectors=vectors,
        chunk_ids=tuple(verified_chunk_ids),
        chunks_by_id=MappingProxyType(chunks_by_id),
        manifest=MappingProxyType(manifest),
    )
