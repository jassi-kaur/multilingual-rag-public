
"""Generate and validate full-scope multilingual E5 embedding artifacts."""

from __future__ import annotations

import argparse
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encoder import E5Encoder
from multilingual_rag.embeddings.integrity import (
    CHUNK_ID_HASH_METHOD,
    environment_versions,
    load_snapshot_integrity_record,
    sha256_chunk_ids,
    sha256_file,
)
from multilingual_rag.embeddings.validation import NORM_ATOL
from multilingual_rag.ingestion.metadata_storage import read_chunk_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHUNKS_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "metadata" / "chunks.jsonl"
)
SNAPSHOT_INTEGRITY_PATH = (
    PROJECT_ROOT / "docs" / "e5_snapshot_integrity.json"
)
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "embeddings" / "full"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"


def load_corpus_chunks(chunks_path: Path) -> list[Any]:
    """Load validated chunk metadata while preserving canonical file order."""

    if not chunks_path.is_file():
        raise FileNotFoundError("Processed chunk metadata is unavailable")

    chunks = read_chunk_metadata(chunks_path)

    if not chunks:
        raise ValueError("The full-scope corpus contains no chunks")

    return chunks


def encode_full_corpus(
    chunks: list[Any],
    encoder: E5Encoder,
) -> np.ndarray:
    """Encode all corpus passages without changing their order."""

    if not chunks:
        raise ValueError("Cannot encode an empty corpus")

    texts = [chunk.text for chunk in chunks]
    embeddings = encoder.encode_passages(texts)


    return embeddings


def build_full_manifest(
    chunks: list[Any],
    embeddings: np.ndarray,
    chunks_path: Path,
    embeddings_path: Path,
    config: E5Config,
) -> dict[str, Any]:
    """Build the approved full-scope embedding manifest."""

    if not chunks:
        raise ValueError("Cannot build a manifest for an empty corpus")

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Corpus contains duplicate chunk IDs")

    document_ids = list(dict.fromkeys(chunk.document_id for chunk in chunks))
    snapshot = load_snapshot_integrity_record(
    SNAPSHOT_INTEGRITY_PATH,
    config,
)

    norms = np.linalg.norm(
        embeddings.astype(np.float64),
        axis=1,
    )
    max_norm_error = float(np.max(np.abs(norms - 1.0)))

    relative_embeddings_path = embeddings_path.relative_to(
        PROJECT_ROOT
    ).as_posix()

    return {
        "schema_version": "1.1.0",
        "artifact_type": "multilingual_e5_embeddings",
        "scope": "full",
        "run_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "model_name": config.model_name,
            "revision": config.revision,
            "model_safetensors_sha256": snapshot[
                "model_safetensors_sha256"
            ],
            "embedding_dimension": config.embedding_dimension,
            "max_seq_length": config.max_seq_length,
            "device": config.device,
            "dtype": config.dtype,
            "local_files_only": config.local_files_only,
        },
        "snapshot_files": snapshot["files"],
        "encoding": {
            "query_prefix": config.query_prefix,
            "passage_prefix": config.passage_prefix,
            "normalize_embeddings": config.normalize_embeddings,
            "batch_size": config.batch_size,
        },
        "environment": environment_versions(),
        "corpus": {
            "chunks_file": chunks_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "chunks_file_sha256": sha256_file(chunks_path),
            "ordering": "canonical_source_order",
            "chunk_count": len(chunks),
            "document_ids": document_ids,
            "chunk_id_hash_method": CHUNK_ID_HASH_METHOD,
            "chunk_id_sequence_sha256": sha256_chunk_ids(chunk_ids),
        },
        "vectors": {
            "file": relative_embeddings_path,
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "sha256": None,
        },
        "chunk_ids": chunk_ids,
        "validation": {
            "norm_atol": NORM_ATOL,
            "max_abs_norm_error": max_norm_error,
        },
    }



def verify_embedding_artifacts(
    embeddings_path: Path,
    manifest_path: Path,
    expected_chunk_ids: list[str],
    config: E5Config,
) -> dict[str, Any]:
    """Verify full-scope artifacts using the shared artifact verifier."""

    from multilingual_rag.embeddings.artifacts import (
        verify_embedding_artifacts as verify_shared_artifacts,
    )

    expected_chunks = load_corpus_chunks(CHUNKS_PATH)

    actual_chunk_ids = [
        chunk.chunk_id for chunk in expected_chunks
    ]

    if actual_chunk_ids != expected_chunk_ids:
        raise ValueError(
            "Expected chunk IDs do not match canonical corpus order"
        )

    return verify_shared_artifacts(
        scope="full",
        chunks_path=CHUNKS_PATH,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        expected_chunks=expected_chunks,
        config=config,
        snapshot_integrity_path=SNAPSHOT_INTEGRITY_PATH,
        project_root=PROJECT_ROOT,
        manifest_embeddings_path=EMBEDDINGS_PATH,
    )



def write_embedding_artifacts(
    embeddings: np.ndarray,
    manifest: dict[str, Any],
    chunk_ids: list[str],
    config: E5Config,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate and transactionally publish full-scope artifacts."""

    from multilingual_rag.embeddings.artifacts import publish_artifacts

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not overwrite and (
        EMBEDDINGS_PATH.exists() or MANIFEST_PATH.exists()
    ):
        raise FileExistsError(
            "Full-scope artifacts already exist; explicit overwrite is required"
        )

    temp_embeddings = None
    temp_manifest = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npy",
            prefix=".embeddings-",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:
            temp_embeddings = Path(file.name)
            np.save(file, embeddings, allow_pickle=False)

        manifest["vectors"]["sha256"] = sha256_file(temp_embeddings)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".json",
            prefix=".manifest-",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:
            temp_manifest = Path(file.name)
            json.dump(
                manifest,
                file,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            file.write("\n")

        # Verify the staged files before publishing either one.
        result = verify_embedding_artifacts(
            temp_embeddings,
            temp_manifest,
            chunk_ids,
            config,
        )

        # Publish both files with shared rollback protection.
        publish_artifacts(
            temporary_paths=(temp_embeddings, temp_manifest),
            final_paths=(EMBEDDINGS_PATH, MANIFEST_PATH),
            overwrite=overwrite,
        )

        return result

    finally:
        if temp_embeddings is not None:
            temp_embeddings.unlink(missing_ok=True)

        if temp_manifest is not None:
            temp_manifest.unlink(missing_ok=True)


def main() -> None:
    """Run full-scope corpus encoding from the project root."""

    parser = argparse.ArgumentParser(
        description="Generate full-scope multilingual E5 embeddings."
    )
    parser.add_argument(
        "--scope",
        choices=["full"],
        required=True,
        help="Artifact scope to generate.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing full-scope artifacts.",
    )
    args = parser.parse_args()

    config = E5Config()

    chunks = load_corpus_chunks(CHUNKS_PATH)
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    # Confirm that both final outputs are ignored by Git before writing.
    import subprocess

    for path in (EMBEDDINGS_PATH, MANIFEST_PATH):
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        check = subprocess.run(
            ["git", "check-ignore", "-q", relative_path],
            cwd=PROJECT_ROOT,
            check=False,
        )
        if check.returncode != 0:
            raise RuntimeError(
                "Embedding output path is not confirmed Git-ignored"
            )

    encoder = E5Encoder(config)
    embeddings = encode_full_corpus(chunks, encoder)

    manifest = build_full_manifest(
        chunks,
        embeddings,
        CHUNKS_PATH,
        EMBEDDINGS_PATH,
        config,
    )

    result = write_embedding_artifacts(
        embeddings,
        manifest,
        chunk_ids,
        config,
        overwrite=args.overwrite,
    )

    print("Full-scope embedding generation verified.")
    print(f"Chunk count: {result['chunk_count']}")
    print(f"Vector shape: {result['shape']}")
    print(f"Vector dtype: {result['dtype']}")
    print(f"Vector SHA-256: {result['vector_sha256']}")
    print(
        "Chunk ID sequence SHA-256: "
        f"{result['chunk_id_sequence_sha256']}"
    )
    print(f"Maximum absolute norm error: {result['max_abs_norm_error']:.8f}")


if __name__ == "__main__":
    main()
