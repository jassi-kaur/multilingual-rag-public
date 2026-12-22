
"""Shared verification and transactional publishing for embedding artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.integrity import (
    CHUNK_ID_HASH_METHOD,
    environment_versions,
    load_snapshot_integrity_record,
    sha256_chunk_ids,
    sha256_file,
)
from multilingual_rag.embeddings.validation import (
    LEGACY_NORM_ATOL,
    NORM_ATOL,
    validate_embeddings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TOP_LEVEL_KEYS = {
    "schema_version",
    "artifact_type",
    "scope",
    "run_id",
    "created_at_utc",
    "model",
    "snapshot_files",
    "encoding",
    "environment",
    "corpus",
    "vectors",
    "chunk_ids",
    "validation",
}

MODEL_KEYS = {
    "model_name",
    "revision",
    "model_safetensors_sha256",
    "embedding_dimension",
    "max_seq_length",
    "device",
    "dtype",
    "local_files_only",
}

ENCODING_KEYS = {
    "query_prefix",
    "passage_prefix",
    "normalize_embeddings",
    "batch_size",
}

ENVIRONMENT_KEYS = {
    "python",
    "numpy",
    "torch",
    "sentence_transformers",
    "transformers",
}

FULL_CORPUS_KEYS = {
    "chunks_file",
    "chunks_file_sha256",
    "ordering",
    "chunk_count",
    "document_ids",
    "chunk_id_hash_method",
    "chunk_id_sequence_sha256",
}

PUBLIC_CORPUS_KEYS = FULL_CORPUS_KEYS | {
    "allowlist_file",
    "allowlist_sha256",
}

VECTOR_KEYS = {
    "file",
    "shape",
    "dtype",
    "sha256",
}

LEGACY_VALIDATION_KEYS = {
    "provisional_norm_tolerance",
    "max_abs_norm_error",
}

VALIDATION_KEYS_V1_1 = {
    "norm_atol",
    "max_abs_norm_error",
}


def _read_json(path: Path, description: str) -> Any:
    """Read UTF-8 JSON and reject duplicate object keys."""

    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"{description} contains a duplicate JSON key"
                )
            result[key] = value

        return result

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except FileNotFoundError:
        raise
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{description} is invalid JSON") from exc


def _require_keys(
    value: Any,
    expected_keys: set[str],
    description: str,
) -> None:
    """Require a JSON object with an exact key set."""

    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError(f"{description} has an unexpected structure")


def _relative_path(
    path: Path,
    project_root: Path,
    description: str,
    *,
    must_exist: bool = True,
) -> str:
    """Return a normalized project-relative POSIX path."""

    try:
        resolved_path = path.resolve(strict=must_exist)
        resolved_root = project_root.resolve(strict=True)
        relative = resolved_path.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{description} must be inside the project directory"
        ) from exc

    return relative.as_posix()


def _validate_config_sections(
    manifest: dict[str, Any],
    config: E5Config,
) -> None:
    """Compare manifest model and encoding settings with E5Config."""

    model = manifest["model"]
    encoding = manifest["encoding"]

    _require_keys(model, MODEL_KEYS, "Manifest model section")
    _require_keys(encoding, ENCODING_KEYS, "Manifest encoding section")

    expected_model = {
        "model_name": config.model_name,
        "revision": config.revision,
        "embedding_dimension": config.embedding_dimension,
        "max_seq_length": config.max_seq_length,
        "device": config.device,
        "dtype": config.dtype,
        "local_files_only": config.local_files_only,
    }

    for key, expected_value in expected_model.items():
        if model[key] != expected_value:
            raise ValueError(
                f"Manifest model setting {key!r} does not match E5Config"
            )

    expected_encoding = {
        "query_prefix": config.query_prefix,
        "passage_prefix": config.passage_prefix,
        "normalize_embeddings": config.normalize_embeddings,
        "batch_size": config.batch_size,
    }

    for key, expected_value in expected_encoding.items():
        if encoding[key] != expected_value:
            raise ValueError(
                f"Manifest encoding setting {key!r} does not match E5Config"
            )


def _validate_environment(manifest: dict[str, Any]) -> None:
    """Require the expected environment keys and non-empty strings."""

    environment = manifest["environment"]

    _require_keys(
        environment,
        ENVIRONMENT_KEYS,
        "Manifest environment section",
    )

    for key, value in environment.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Manifest environment value {key!r} must be a non-empty string"
            )


def _chunk_metadata_record(chunk: Any) -> dict[str, Any]:
    """Convert validated chunk metadata into its JSON representation."""

    if hasattr(chunk, "model_dump"):
        return chunk.model_dump(mode="json")

    if isinstance(chunk, dict):
        return chunk

    raise ValueError("Expected chunk metadata must be a model or dictionary")


def _validate_chunks_file(
    chunks_path: Path,
    expected_chunks: list[Any],
) -> None:
    """Compare every JSONL record with the expected ordered metadata."""

    try:
        raw_lines = chunks_path.read_bytes().splitlines()
    except OSError as exc:
        raise ValueError("Unable to read the chunks file") from exc

    if len(raw_lines) != len(expected_chunks):
        raise ValueError("Chunks file has an incorrect record count")

    for index, raw_line in enumerate(raw_lines):
        try:
            record = json.loads(raw_line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Chunks file contains invalid JSON") from exc

        if not isinstance(record, dict):
            raise ValueError("Chunks file contains an invalid record")

        if record != _chunk_metadata_record(expected_chunks[index]):
            raise ValueError(
                "Chunks file record does not match expected metadata"
            )


def _verify_and_load_embedding_artifacts(
    scope: str,
    chunks_path: Path,
    embeddings_path: Path,
    manifest_path: Path,
    expected_chunks: list[Any],
    config: E5Config,
    snapshot_integrity_path: Path,
    *,
    allowed_document_ids: set[str] | None = None,
    allowlist_path: Path | None = None,
    project_root: Path | None = None,
    manifest_chunks_path: Path | None = None,
    manifest_embeddings_path: Path | None = None,
    snapshot_integrity: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any], dict[str, Any]]:
    """Verify full-scope or public-scope embedding artifacts.

    The function never rebuilds or modifies artifacts.
    """

    if scope not in {"full", "public"}:
        raise ValueError("scope must be either 'full' or 'public'")

    if not isinstance(config, E5Config):
        raise ValueError("config must be an E5Config instance")

    if not isinstance(expected_chunks, list) or not expected_chunks:
        raise ValueError("expected_chunks must be a non-empty list")

    if scope == "public":
        if not isinstance(allowed_document_ids, set) or not allowed_document_ids:
            raise ValueError(
                "Public verification requires non-empty allowed_document_ids"
            )

        if allowlist_path is None:
            raise ValueError("Public verification requires allowlist_path")

        if not allowlist_path.is_file():
            raise FileNotFoundError("Public allowlist file is unavailable")

    elif allowed_document_ids is not None or allowlist_path is not None:
        raise ValueError(
            "Full-scope verification must not receive public allowlist arguments"
        )

    required_paths = (
        chunks_path,
        embeddings_path,
        manifest_path,
        snapshot_integrity_path,
    )

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required embedding artifact is unavailable: {path.name}"
            )

    root = project_root if project_root is not None else PROJECT_ROOT

    manifest = _read_json(manifest_path, "Embedding manifest")

    _require_keys(manifest, TOP_LEVEL_KEYS, "Embedding manifest")

    schema_version = manifest["schema_version"]

    if schema_version not in ("1.0.0", "1.1.0"):
        raise ValueError("Unsupported embedding manifest schema version")

    if schema_version == "1.0.0":
        expected_validation_keys = LEGACY_VALIDATION_KEYS
        expected_norm_atol = LEGACY_NORM_ATOL
        tolerance_key = "provisional_norm_tolerance"
    else:
        expected_validation_keys = VALIDATION_KEYS_V1_1
        expected_norm_atol = NORM_ATOL
        tolerance_key = "norm_atol"

    if manifest["artifact_type"] != "multilingual_e5_embeddings":
        raise ValueError("Manifest artifact type is invalid")

    if manifest["scope"] != scope:
        raise ValueError("Manifest scope does not match requested scope")

    if not isinstance(manifest["run_id"], str) or not manifest["run_id"].strip():
        raise ValueError("Manifest run_id must be a non-empty string")

    if (
        not isinstance(manifest["created_at_utc"], str)
        or not manifest["created_at_utc"].strip()
    ):
        raise ValueError("Manifest created_at_utc must be a non-empty string")

    _validate_config_sections(manifest, config)
    _validate_environment(manifest)

    corpus = manifest["corpus"]

    expected_corpus_keys = (
        FULL_CORPUS_KEYS if scope == "full" else PUBLIC_CORPUS_KEYS
    )

    _require_keys(
        corpus,
        expected_corpus_keys,
        "Manifest corpus structure",
    )

    expected_snapshot = (
        snapshot_integrity
        if snapshot_integrity is not None
        else load_snapshot_integrity_record(
            snapshot_integrity_path,
            config,
        )
    )

    manifest_snapshot_files = manifest["snapshot_files"]

    if not isinstance(manifest_snapshot_files, list):
        raise ValueError(
            "Manifest snapshot integrity does not match approved snapshot"
        )

    manifest_snapshot_by_name = {}

    for record in manifest_snapshot_files:
        if not isinstance(record, dict):
            raise ValueError(
                "Manifest snapshot integrity does not match approved snapshot"
            )

        filename = record.get("name")

        if not isinstance(filename, str) or filename in manifest_snapshot_by_name:
            raise ValueError(
                "Manifest snapshot integrity does not match approved snapshot"
            )

        manifest_snapshot_by_name[filename] = record

    expected_snapshot_by_name = {
        record["name"]: record
        for record in expected_snapshot["files"]
    }

    if manifest_snapshot_by_name != expected_snapshot_by_name:
        raise ValueError(
            "Manifest snapshot integrity does not match approved snapshot"
        )

    model_digest = manifest["model"]["model_safetensors_sha256"]

    if model_digest != expected_snapshot["model_safetensors_sha256"]:
        raise ValueError("Manifest model safetensors digest is incorrect")

    vectors_manifest = manifest["vectors"]
    _require_keys(
        vectors_manifest,
        VECTOR_KEYS,
        "Manifest vectors section",
    )

    validation_manifest = manifest["validation"]
    _require_keys(
        validation_manifest,
        expected_validation_keys,
        "Manifest validation section",
    )

    # Check the schema-specific tolerance before validating the vectors.
    recorded_norm_atol = validation_manifest[tolerance_key]

    if (
        not isinstance(recorded_norm_atol, (int, float))
        or isinstance(recorded_norm_atol, bool)
        or not np.isfinite(recorded_norm_atol)
        or recorded_norm_atol != expected_norm_atol
    ):
        raise ValueError("Manifest norm tolerance is incorrect")

    chunk_ids = [chunk.chunk_id for chunk in expected_chunks]
    document_ids = list(
        dict.fromkeys(chunk.document_id for chunk in expected_chunks)
    )

    if (
        any(not isinstance(value, str) or not value for value in chunk_ids)
        or len(set(chunk_ids)) != len(chunk_ids)
    ):
        raise ValueError("Expected chunks contain invalid or duplicate chunk IDs")

    if (
        any(not isinstance(value, str) or not value for value in document_ids)
        or len(set(document_ids)) != len(document_ids)
    ):
        raise ValueError("Expected chunks contain invalid document IDs")

    if manifest["chunk_ids"] != chunk_ids:
        raise ValueError("Manifest chunk ID order does not match expected order")

    if corpus["ordering"] != "canonical_source_order":
        raise ValueError("Manifest corpus ordering is invalid")

    if corpus["chunk_count"] != len(expected_chunks):
        raise ValueError("Manifest chunk count does not match expected chunks")

    if corpus["document_ids"] != document_ids:
        raise ValueError("Manifest document IDs do not match expected chunks")

    if corpus["chunk_id_hash_method"] != CHUNK_ID_HASH_METHOD:
        raise ValueError("Manifest chunk ID hash method is invalid")

    expected_id_digest = sha256_chunk_ids(chunk_ids)

    if corpus["chunk_id_sequence_sha256"] != expected_id_digest:
        raise ValueError("Manifest ordered chunk ID hash is incorrect")

    manifest_chunks_target = (
        manifest_chunks_path
        if manifest_chunks_path is not None
        else chunks_path
    )

    expected_chunks_file = _relative_path(
        manifest_chunks_target,
        root,
        "Manifest chunks file",
        must_exist=manifest_chunks_path is None,
    )

    if corpus["chunks_file"] != expected_chunks_file:
        raise ValueError("Manifest chunks file path is incorrect")

    if (
        not isinstance(corpus["chunks_file_sha256"], str)
        or corpus["chunks_file_sha256"] != sha256_file(chunks_path)
    ):
        raise ValueError("Manifest chunks file hash does not match")

    if scope == "public":
        assert allowed_document_ids is not None
        assert allowlist_path is not None

        if not set(document_ids).issubset(allowed_document_ids):
            raise ValueError(
                "Expected public chunks contain a non-allowlisted document"
            )

        if corpus["chunks_file"] == (
            "datasets/processed/metadata/chunks.jsonl"
        ):
            raise ValueError(
                "Public manifest must not reference the private full-corpus chunks file"
            )

        expected_allowlist_file = _relative_path(
            allowlist_path,
            root,
            "Allowlist file",
        )

        if corpus["allowlist_file"] != expected_allowlist_file:
            raise ValueError("Manifest allowlist path is incorrect")

        if corpus["allowlist_sha256"] != sha256_file(allowlist_path):
            raise ValueError("Manifest allowlist hash does not match")

    manifest_embeddings_target = (
        manifest_embeddings_path
        if manifest_embeddings_path is not None
        else embeddings_path
    )

    vector_path_label = (
        "Manifest vector file"
        if manifest_embeddings_path is not None
        else "Vector file"
    )

    expected_vector_file = _relative_path(
        manifest_embeddings_target,
        root,
        vector_path_label,
        must_exist=manifest_embeddings_path is None,
    )

    if vectors_manifest["file"] != expected_vector_file:
        raise ValueError(f"{vector_path_label} path is incorrect")

    try:
        vector_bytes = embeddings_path.read_bytes()
    except OSError as exc:
        raise ValueError("Saved vector file cannot be read") from exc

    vector_digest = hashlib.sha256(vector_bytes).hexdigest()

    if vectors_manifest["sha256"] != vector_digest:
        raise ValueError("Saved vector file hash does not match manifest")

    try:
        vectors = np.load(io.BytesIO(vector_bytes), allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError("Saved vector file cannot be loaded") from exc

    validate_embeddings(
        vectors,
        config,
        expected_rows=len(expected_chunks),
        norm_atol=expected_norm_atol,
    )

    if vectors_manifest["shape"] != list(vectors.shape):
        raise ValueError("Manifest vector shape does not match saved vectors")

    if vectors_manifest["dtype"] != str(vectors.dtype):
        raise ValueError("Manifest vector dtype does not match saved vectors")

    _validate_chunks_file(chunks_path, expected_chunks)

    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0)))

    recorded_norm_error = validation_manifest["max_abs_norm_error"]

    if (
        not isinstance(recorded_norm_error, (int, float))
        or isinstance(recorded_norm_error, bool)
        or not np.isclose(
            recorded_norm_error,
            max_norm_error,
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ValueError("Manifest maximum norm error does not match vectors")

    summary = {
        "scope": scope,
        "chunk_count": len(expected_chunks),
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "vector_sha256": vector_digest,
        "chunk_id_sequence_sha256": expected_id_digest,
        "max_abs_norm_error": max_norm_error,
    }

    return vectors, chunk_ids, manifest, summary


def verify_embedding_artifacts(
    scope: str,
    chunks_path: Path,
    embeddings_path: Path,
    manifest_path: Path,
    expected_chunks: list[Any],
    config: E5Config,
    snapshot_integrity_path: Path,
    *,
    allowed_document_ids: set[str] | None = None,
    allowlist_path: Path | None = None,
    project_root: Path | None = None,
    manifest_chunks_path: Path | None = None,
    manifest_embeddings_path: Path | None = None,
    snapshot_integrity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify embedding artifacts and return their verification summary."""

    _, _, _, summary = _verify_and_load_embedding_artifacts(
        scope=scope,
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        expected_chunks=expected_chunks,
        config=config,
        snapshot_integrity_path=snapshot_integrity_path,
        allowed_document_ids=allowed_document_ids,
        allowlist_path=allowlist_path,
        project_root=project_root,
        manifest_chunks_path=manifest_chunks_path,
        manifest_embeddings_path=manifest_embeddings_path,
        snapshot_integrity=snapshot_integrity,
    )
    return summary


def load_verified_embedding_artifacts(
    scope: str,
    chunks_path: Path,
    embeddings_path: Path,
    manifest_path: Path,
    expected_chunks: list[Any],
    config: E5Config,
    snapshot_integrity_path: Path,
    *,
    allowed_document_ids: set[str] | None = None,
    allowlist_path: Path | None = None,
    project_root: Path | None = None,
    manifest_chunks_path: Path | None = None,
    manifest_embeddings_path: Path | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Verify artifacts before returning vectors, ordered chunk IDs and manifest."""

    vectors, chunk_ids, manifest, _ = _verify_and_load_embedding_artifacts(
        scope=scope,
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        manifest_path=manifest_path,
        expected_chunks=expected_chunks,
        config=config,
        snapshot_integrity_path=snapshot_integrity_path,
        allowed_document_ids=allowed_document_ids,
        allowlist_path=allowlist_path,
        project_root=project_root,
        manifest_chunks_path=manifest_chunks_path,
        manifest_embeddings_path=manifest_embeddings_path,
    )

    vectors.setflags(write=False)

    return vectors, chunk_ids, manifest


def publish_artifacts(
    temporary_paths: tuple[Path, ...],
    final_paths: tuple[Path, ...],
    *,
    overwrite: bool = False,
) -> None:
    """Publish multiple files transactionally with backup and rollback."""

    if not isinstance(temporary_paths, tuple) or not isinstance(final_paths, tuple):
        raise ValueError("temporary_paths and final_paths must be tuples")

    if not temporary_paths or len(temporary_paths) != len(final_paths):
        raise ValueError("Temporary and final path counts must match and be non-empty")

    if len(set(final_paths)) != len(final_paths):
        raise ValueError("Final output paths must be unique")

    if len(set(temporary_paths)) != len(temporary_paths):
        raise ValueError("Temporary paths must be unique")

    for temporary_path in temporary_paths:
        if not temporary_path.is_file():
            raise FileNotFoundError(
                f"Temporary artifact is unavailable: {temporary_path.name}"
            )

    for final_path in final_paths:
        if not final_path.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory is unavailable: {final_path.parent}"
            )

    existing = [path for path in final_paths if path.exists()]

    if existing and not overwrite:
        raise FileExistsError(
            "Embedding artifacts already exist; explicit overwrite is required"
        )

    backup_paths: dict[Path, Path] = {}
    published_paths: list[Path] = []

    try:
        for final_path in final_paths:
            if final_path.exists():
                backup_path = final_path.with_name(
                    f".{final_path.name}.backup-{uuid.uuid4().hex}"
                )
                final_path.replace(backup_path)
                backup_paths[final_path] = backup_path

        for temporary_path, final_path in zip(
            temporary_paths,
            final_paths,
        ):
            temporary_path.replace(final_path)
            published_paths.append(final_path)

    except Exception:
        for final_path in reversed(published_paths):
            final_path.unlink(missing_ok=True)

        restoration_errors = []

        for final_path, backup_path in backup_paths.items():
            try:
                if backup_path.exists():
                    backup_path.replace(final_path)
            except OSError as exc:
                restoration_errors.append(exc)

        if restoration_errors:
            raise RuntimeError(
                "Artifact publishing failed and at least one backup "
                "could not be restored"
            ) from restoration_errors[0]

        raise

    else:
        for backup_path in backup_paths.values():
            backup_path.unlink(missing_ok=True)
