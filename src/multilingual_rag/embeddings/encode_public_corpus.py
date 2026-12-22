
"""Generate and validate public-scope multilingual E5 embedding artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encoder import E5Encoder
from multilingual_rag.embeddings.integrity import (
    load_snapshot_integrity_record,
)
from multilingual_rag.embeddings.validation import (
    NORM_ATOL,
    validate_embeddings,
)
from multilingual_rag.ingestion.metadata_storage import (
    read_chunk_metadata,
    read_document_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DOCUMENTS_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "metadata" / "documents.jsonl"
)
CHUNKS_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "metadata" / "chunks.jsonl"
)
CORPUS_MANIFEST_PATH = PROJECT_ROOT / "configs" / "corpus_manifest.json"
ALLOWLIST_PATH = (
    PROJECT_ROOT / "datasets" / "evaluation" / "public_document_allowlist.json"
)
SNAPSHOT_INTEGRITY_PATH = (
    PROJECT_ROOT / "docs" / "e5_snapshot_integrity.json"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "embeddings" / "public"
PUBLIC_CHUNKS_PATH = OUTPUT_DIR / "chunks.public.jsonl"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

CHUNK_ID_HASH_METHOD = "sha256_utf8_ids_joined_by_lf_without_trailing_newline"

ALLOWLIST_FIELDS = (
    "document_id",
    "source",
    "licence",
    "licence_url",
    "title",
    "origin",
)


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 digest."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def sha256_chunk_ids(chunk_ids: list[str]) -> str:
    """Hash ordered chunk IDs joined by LF without a trailing LF."""

    return hashlib.sha256(
        "\n".join(chunk_ids).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path, description: str) -> Any:
    """Read UTF-8 JSON with a generic, non-sensitive error."""

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{description} is unavailable or invalid") from exc


def load_public_allowlist(
    allowlist_path: Path = ALLOWLIST_PATH,
) -> tuple[dict, list[dict]]:
    """Load and validate the approved public-document allowlist."""

    data = _read_json(allowlist_path, "Public allowlist")

    if (
        not isinstance(data, dict)
        or data.get("allowlist_schema_version") != 1
    ):
        raise ValueError("Public allowlist schema version is invalid")

    documents = data.get("documents")

    if not isinstance(documents, list) or not documents:
        raise ValueError("Public allowlist must contain documents")

    seen_ids = set()

    for entry in documents:
        if not isinstance(entry, dict):
            raise ValueError("Public allowlist contains an invalid entry")

        for field in ALLOWLIST_FIELDS:
            value = entry.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
                or "<TO BE" in value.upper()
            ):
                raise ValueError("Public allowlist contains an invalid field")

        document_id = entry["document_id"]

        if not re.fullmatch(r"doc_[0-9a-f]{64}", document_id):
            raise ValueError("Public allowlist contains an invalid document ID")

        if document_id in seen_ids:
            raise ValueError("Public allowlist contains duplicate document IDs")

        seen_ids.add(document_id)

    return data, documents


def validate_public_documents(
    allowlist_documents: list[dict],
    document_metadata: list[Any],
    corpus_manifest: list[dict],
) -> dict[str, Any]:
    """Validate allowlisted IDs against metadata and the corpus manifest."""

    if not isinstance(corpus_manifest, list):
        raise ValueError("Corpus manifest must be a list")

    metadata_by_id = {}

    for document in document_metadata:
        if document.document_id in metadata_by_id:
            raise ValueError("Document metadata contains duplicate IDs")

        metadata_by_id[document.document_id] = document

    manifest_by_id = {}

    for record in corpus_manifest:
        if not isinstance(record, dict):
            raise ValueError("Corpus manifest contains an invalid record")

        document_id = record.get("document_id")

        if not isinstance(document_id, str):
            raise ValueError("Corpus manifest contains an invalid identity")

        if document_id in manifest_by_id:
            raise ValueError("Corpus manifest contains duplicate IDs")

        manifest_by_id[document_id] = record

    validated = {}

    for entry in allowlist_documents:
        document_id = entry["document_id"]

        metadata = metadata_by_id.get(document_id)
        record = manifest_by_id.get(document_id)

        if metadata is None or record is None:
            raise ValueError(
                "An allowlisted document is missing from validated corpus records"
            )

        if (
            record.get("document_id") != document_id
            or record.get("sha256") != metadata.sha256
            or document_id != f"doc_{metadata.sha256}"
        ):
            raise ValueError("Allowlisted document identity does not match")

        relative_pdf_path = record.get("path")

        if (
            not isinstance(relative_pdf_path, str)
            or not relative_pdf_path.strip()
        ):
            raise ValueError("Allowlisted document has an invalid manifest path")

        candidate = Path(relative_pdf_path)

        if candidate.is_absolute():
            raise ValueError("Corpus manifest PDF path must be project-relative")

        pdf_path = (PROJECT_ROOT / candidate).resolve()

        try:
            pdf_path.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise ValueError(
                "Corpus manifest PDF path escapes project root"
            ) from exc

        # Re-verify the original PDF whenever it is available locally.
        if pdf_path.is_file():
            actual_hash = sha256_file(pdf_path)

            if (
                actual_hash != metadata.sha256
                or actual_hash != record.get("sha256")
                or f"doc_{actual_hash}" != document_id
            ):
                raise ValueError("Allowlisted PDF identity verification failed")

        validated[document_id] = metadata

    return validated


def select_public_chunks(
    chunks: list[Any],
    public_documents: dict[str, Any],
    chunks_path: Path,
) -> tuple[list[Any], list[bytes]]:
    """Select public chunks in canonical order and preserve raw JSONL lines."""

    if not chunks_path.is_file():
        raise FileNotFoundError("Processed chunk metadata is unavailable")

    raw_lines = chunks_path.read_bytes().splitlines(keepends=True)

    if len(raw_lines) != len(chunks):
        raise ValueError("Raw chunk records do not align with validated metadata")

    selected_chunks = []
    selected_lines = []
    selected_counts = {
        document_id: 0 for document_id in public_documents
    }

    for index, chunk in enumerate(chunks):
        if chunk.document_id not in public_documents:
            continue

        raw_line = raw_lines[index]

        if not raw_line.strip():
            raise ValueError("Chunk metadata contains an empty JSONL record")

        try:
            raw_record = json.loads(raw_line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("A public chunk record is invalid JSON") from exc

        if not isinstance(raw_record, dict):
            raise ValueError("A public chunk record has an invalid structure")

        expected_record = chunk.model_dump(mode="json")

        if raw_record != expected_record:
            raise ValueError(
                "Raw chunk record does not match validated metadata"
            )

        selected_chunks.append(chunk)
        selected_lines.append(raw_line)
        selected_counts[chunk.document_id] += 1

    if not selected_chunks:
        raise ValueError("The public allowlist selected no corpus chunks")

    for document_id, metadata in public_documents.items():
        if selected_counts[document_id] != metadata.chunk_count:
            raise ValueError("Public chunk count does not match document metadata")

    chunk_ids = [chunk.chunk_id for chunk in selected_chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Selected public chunks contain duplicate IDs")

    return selected_chunks, selected_lines


def encode_public_corpus(
    chunks: list[Any],
    encoder: E5Encoder,
) -> np.ndarray:
    """Independently encode public passages using the pinned E5 encoder."""

    if not chunks:
        raise ValueError("Cannot encode an empty public corpus")

    embeddings = encoder.encode_passages(
        [chunk.text for chunk in chunks]
    )

    validate_embeddings(
        embeddings,
        encoder.config,
        expected_rows=len(chunks),
    )

    return embeddings


def _load_snapshot_integrity() -> dict[str, Any]:
    """Load and validate the approved snapshot integrity record."""

    return load_snapshot_integrity_record(
        SNAPSHOT_INTEGRITY_PATH,
        E5Config(),
    )


def _environment_versions() -> dict[str, str]:
    """Return actual runtime package versions."""

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": version("torch"),
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"),
    }


def build_public_manifest(
    chunks: list[Any],
    embeddings: np.ndarray,
    public_chunks_path: Path,
    public_chunks_sha256: str,
    embeddings_path: Path,
    allowlist_path: Path,
    allowlist_documents: list[dict],
    config: E5Config,
) -> dict[str, Any]:
    """Build a manifest containing public-scope data only."""

    if not chunks:
        raise ValueError("Cannot build a manifest for an empty public corpus")

    if not re.fullmatch(r"[0-9a-f]{64}", public_chunks_sha256):
        raise ValueError("Public chunks SHA-256 is invalid")

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Public corpus contains duplicate chunk IDs")

    allowed_ids = {
        entry["document_id"] for entry in allowlist_documents
    }
    document_ids = list(
        dict.fromkeys(chunk.document_id for chunk in chunks)
    )

    if not set(document_ids).issubset(allowed_ids):
        raise ValueError("Public corpus contains a non-allowlisted document")

    snapshot = _load_snapshot_integrity()

    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0)))

    return {
        "schema_version": "1.1.0",
        "artifact_type": "multilingual_e5_embeddings",
        "scope": "public",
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
        "environment": _environment_versions(),
        "corpus": {
            "chunks_file": public_chunks_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "chunks_file_sha256": public_chunks_sha256,
            "ordering": "canonical_source_order",
            "chunk_count": len(chunks),
            "document_ids": document_ids,
            "chunk_id_hash_method": CHUNK_ID_HASH_METHOD,
            "chunk_id_sequence_sha256": sha256_chunk_ids(chunk_ids),
            "allowlist_file": allowlist_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "allowlist_sha256": sha256_file(allowlist_path),
        },
        "vectors": {
            "file": embeddings_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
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





def verify_public_artifacts(
    chunks_path: Path,
    embeddings_path: Path,
    manifest_path: Path,
    expected_chunks: list[Any],
    allowed_document_ids: set[str],
    config: E5Config,
) -> dict[str, Any]:
    """Verify public artifacts using the shared artifact verifier."""

    from multilingual_rag.embeddings.artifacts import (
        verify_embedding_artifacts as verify_shared_artifacts,
    )

    return verify_shared_artifacts(
        scope="public",
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        expected_chunks=expected_chunks,
        config=config,
        snapshot_integrity_path=SNAPSHOT_INTEGRITY_PATH,
        snapshot_integrity=_load_snapshot_integrity(),
        allowed_document_ids=allowed_document_ids,
        allowlist_path=ALLOWLIST_PATH,
        project_root=PROJECT_ROOT,
        manifest_chunks_path=PUBLIC_CHUNKS_PATH,
        manifest_embeddings_path=EMBEDDINGS_PATH,
    )

def _confirm_git_ignored(paths: tuple[Path, ...]) -> None:
    """Require every final output path to be ignored by Git."""

    for path in paths:
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()

        result = subprocess.run(
            ["git", "check-ignore", "-q", relative_path],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "A public artifact output path is not confirmed Git-ignored"
            )



def _publish_artifacts(
    temporary_paths: tuple[Path, Path, Path],
    final_paths: tuple[Path, Path, Path],
    overwrite: bool,
) -> None:
    """Publish public artifacts using the shared transactional publisher."""

    from multilingual_rag.embeddings.artifacts import (
        publish_artifacts as publish_shared_artifacts,
    )

    publish_shared_artifacts(
        temporary_paths,
        final_paths,
        overwrite=overwrite,
    )


def write_public_artifacts(
    raw_lines: list[bytes],
    embeddings: np.ndarray,
    manifest: dict[str, Any],
    expected_chunks: list[Any],
    allowed_document_ids: set[str],
    config: E5Config,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stage, verify, and publish the public artifact set."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_paths = (
        PUBLIC_CHUNKS_PATH,
        EMBEDDINGS_PATH,
        MANIFEST_PATH,
    )

    temporary_paths: list[Path] = []

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".public-chunks-",
            suffix=".jsonl",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:
            temp_chunks = Path(file.name)
            temporary_paths.append(temp_chunks)

            for line in raw_lines:
                file.write(line)

        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".public-embeddings-",
            suffix=".npy",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:
            temp_embeddings = Path(file.name)
            temporary_paths.append(temp_embeddings)

            np.save(
                file,
                embeddings,
                allow_pickle=False,
            )

        # Hash the exact staged files before writing the manifest.
        manifest["corpus"]["chunks_file_sha256"] = sha256_file(
            temp_chunks
        )
        manifest["vectors"]["sha256"] = sha256_file(
            temp_embeddings
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=".public-manifest-",
            suffix=".json",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:
            temp_manifest = Path(file.name)
            temporary_paths.append(temp_manifest)

            json.dump(
                manifest,
                file,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            file.write("\n")

        # Verify the staged files while retaining the intended final paths
        # inside the manifest.
        result = verify_public_artifacts(
            temp_chunks,
            temp_embeddings,
            temp_manifest,
            expected_chunks,
            allowed_document_ids,
            config,
        )

        if not overwrite and any(
            path.exists() for path in final_paths
        ):
            raise FileExistsError(
                "Public artifacts already exist; explicit overwrite is required"
            )

        _publish_artifacts(
            (temp_chunks, temp_embeddings, temp_manifest),
            final_paths,
            overwrite,
        )

        temporary_paths.clear()
        return result

    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def main() -> None:
    """Generate independently encoded public-scope artifacts."""

    parser = argparse.ArgumentParser(
        description="Generate public-scope multilingual E5 embeddings."
    )
    parser.add_argument(
        "--scope",
        choices=["public"],
        required=True,
        help="Artifact scope to generate.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing public-scope artifacts.",
    )
    args = parser.parse_args()

    final_paths = (
        PUBLIC_CHUNKS_PATH,
        EMBEDDINGS_PATH,
        MANIFEST_PATH,
    )

    # Check ignore rules before creating or writing output files.
    _confirm_git_ignored(final_paths)

    if not args.overwrite and any(
        path.exists() for path in final_paths
    ):
        raise FileExistsError(
            "Public artifacts already exist; explicit overwrite is required"
        )

    _, allowlist_documents = load_public_allowlist()

    document_metadata = read_document_metadata(DOCUMENTS_PATH)
    chunks = read_chunk_metadata(CHUNKS_PATH)

    corpus_manifest = _read_json(
        CORPUS_MANIFEST_PATH,
        "Corpus manifest",
    )

    public_documents = validate_public_documents(
        allowlist_documents,
        document_metadata,
        corpus_manifest,
    )

    selected_chunks, raw_lines = select_public_chunks(
        chunks,
        public_documents,
        CHUNKS_PATH,
    )

    allowed_document_ids = {
        entry["document_id"] for entry in allowlist_documents
    }

    config = E5Config()
    encoder = E5Encoder(config)

    # Public passages are independently encoded.
    # No full-scope vector rows are loaded or selected.
    embeddings = encode_public_corpus(
        selected_chunks,
        encoder,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Hash the exact original public JSONL bytes before manifest creation.
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".public-chunks-hash-",
        suffix=".jsonl",
        dir=OUTPUT_DIR,
        delete=False,
    ) as file:
        hash_chunks_path = Path(file.name)

        for line in raw_lines:
            file.write(line)

    try:
        public_chunks_sha256 = sha256_file(hash_chunks_path)
    finally:
        hash_chunks_path.unlink(missing_ok=True)

    manifest = build_public_manifest(
        selected_chunks,
        embeddings,
        PUBLIC_CHUNKS_PATH,
        public_chunks_sha256,
        EMBEDDINGS_PATH,
        ALLOWLIST_PATH,
        allowlist_documents,
        config,
    )

    result = write_public_artifacts(
        raw_lines,
        embeddings,
        manifest,
        selected_chunks,
        allowed_document_ids,
        config,
        overwrite=args.overwrite,
    )

    print("Public-scope embedding generation verified.")
    print(f"Public document count: {len(public_documents)}")
    print(f"Public chunk count: {result['chunk_count']}")
    print(f"Vector shape: {result['shape']}")
    print(f"Vector dtype: {result['dtype']}")
    print(f"Vector SHA-256: {result['vector_sha256']}")
    print(
        "Chunk ID sequence SHA-256: "
        f"{result['chunk_id_sequence_sha256']}"
    )
    print(
        "Maximum absolute norm error: "
        f"{result['max_abs_norm_error']:.8f}"
    )


if __name__ == "__main__":
    main()
