
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from multilingual_rag.embeddings.artifacts import (
    load_verified_embedding_artifacts,
    publish_artifacts,
    verify_embedding_artifacts,
)

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.integrity import (
    EXPECTED_SNAPSHOT_FILES,
)
from multilingual_rag.embeddings.validation import (
    LEGACY_NORM_ATOL,
)


VALID_SHA256 = "a" * 64
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


@dataclass
class SyntheticChunk:
    chunk_id: str
    document_id: str
    text: str

    def model_dump(self, mode="python"):
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
        }


def write_json(path: Path, data: dict) -> Path:
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_snapshot_manifest():
    files = {
        filename: {
            "size": 0,
            "sha256": VALID_SHA256,
        }
        for filename in EXPECTED_SNAPSHOT_FILES
    }

    return {
        "model_name": "intfloat/multilingual-e5-small",
        "revision": MODEL_REVISION,
        "algorithm": "sha256",
        "files": files,
    }


def make_expected_chunks():
    return [
        SyntheticChunk(
            chunk_id="synthetic-chunk-001",
            document_id="synthetic-document-001",
            text="Synthetic passage one.",
        ),
        SyntheticChunk(
            chunk_id="synthetic-chunk-002",
            document_id="synthetic-document-001",
            text="Synthetic passage two.",
        ),
        SyntheticChunk(
            chunk_id="synthetic-chunk-003",
            document_id="synthetic-document-002",
            text="Synthetic passage three.",
        ),
    ]


def write_chunks_file(path: Path, chunks):
    lines = [
        json.dumps(chunk.model_dump(mode="json"))
        for chunk in chunks
    ]

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return path


def make_manifest(
    *,
    scope,
    chunks_path,
    embeddings_path,
    snapshot_path,
    project_root,
    allowlist_path=None,
):
    config = E5Config()

    chunks = make_expected_chunks()
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    document_ids = list(
        dict.fromkeys(chunk.document_id for chunk in chunks)
    )

    vectors = np.zeros(
        (len(chunks), config.embedding_dimension),
        dtype=np.float32,
    )
    vectors[:, 0] = 1.0

    np.save(embeddings_path, vectors, allow_pickle=False)

    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    snapshot_files = [
        {
            "name": name,
            "size": record["size"],
            "sha256": record["sha256"],
        }
        for name, record in sorted(snapshot["files"].items())
    ]

    model = {
        "model_name": config.model_name,
        "revision": config.revision,
        "model_safetensors_sha256": snapshot["files"][
            "model.safetensors"
        ]["sha256"],
        "embedding_dimension": config.embedding_dimension,
        "max_seq_length": config.max_seq_length,
        "device": config.device,
        "dtype": config.dtype,
        "local_files_only": config.local_files_only,
    }

    encoding = {
        "query_prefix": config.query_prefix,
        "passage_prefix": config.passage_prefix,
        "normalize_embeddings": config.normalize_embeddings,
        "batch_size": config.batch_size,
    }

    corpus = {
        "chunks_file": chunks_path.relative_to(project_root).as_posix(),
        "chunks_file_sha256": file_sha256(chunks_path),
        "ordering": "canonical_source_order",
        "chunk_count": len(chunks),
        "document_ids": document_ids,
        "chunk_id_hash_method": (
            "sha256_utf8_ids_joined_by_lf_without_trailing_newline"
        ),
        "chunk_id_sequence_sha256": hashlib.sha256(
            "\n".join(chunk_ids).encode("utf-8")
        ).hexdigest(),
    }

    if scope == "public":
        assert allowlist_path is not None
        corpus["allowlist_file"] = allowlist_path.relative_to(
            project_root
        ).as_posix()
        corpus["allowlist_sha256"] = file_sha256(allowlist_path)

    manifest = {
        "schema_version": "1.0.0",
        "artifact_type": "multilingual_e5_embeddings",
        "scope": scope,
        "run_id": "synthetic-test-run",
        "created_at_utc": "2026-12-09T00:00:00+00:00",
        "model": model,
        "snapshot_files": snapshot_files,
        "encoding": encoding,
        "environment": {
            "python": "3.12.10",
            "numpy": "2.5.5",
            "torch": "2.15.0+cpu",
            "sentence_transformers": "6.3.0",
            "transformers": "5.23.0",
        },
        "corpus": corpus,
        "vectors": {
            "file": embeddings_path.relative_to(project_root).as_posix(),
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
            "sha256": file_sha256(embeddings_path),
        },
        "chunk_ids": chunk_ids,
        "validation": {
            "provisional_norm_tolerance": LEGACY_NORM_ATOL,
            "max_abs_norm_error": 0.0,
        },
    }

    return manifest


@pytest.fixture
def artifact_fixture(tmp_path):
    root = tmp_path / "project"
    root.mkdir()

    chunks_dir = root / "datasets" / "processed" / "metadata"
    vectors_dir = root / "artifacts" / "embeddings" / "full"
    public_dir = root / "artifacts" / "embeddings" / "public"
    docs_dir = root / "docs"
    allowlist_dir = root / "datasets" / "evaluation"

    for directory in (
        chunks_dir,
        vectors_dir,
        public_dir,
        docs_dir,
        allowlist_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    chunks = make_expected_chunks()

    full_chunks_path = chunks_dir / "chunks.jsonl"
    write_chunks_file(full_chunks_path, chunks)

    full_vectors_path = vectors_dir / "embeddings.npy"
    full_manifest_path = vectors_dir / "manifest.json"

    public_chunks_path = public_dir / "chunks.public.jsonl"
    write_chunks_file(public_chunks_path, chunks)

    public_vectors_path = public_dir / "embeddings.npy"
    public_manifest_path = public_dir / "manifest.json"

    snapshot_path = docs_dir / "e5_snapshot_integrity.json"
    write_json(snapshot_path, make_snapshot_manifest())

    allowlist_path = allowlist_dir / "public_document_allowlist.json"
    write_json(
        allowlist_path,
        {"document_ids": [
            "synthetic-document-001",
            "synthetic-document-002",
        ]},
    )

    return {
        "root": root,
        "chunks": chunks,
        "full_chunks": full_chunks_path,
        "full_vectors": full_vectors_path,
        "full_manifest": full_manifest_path,
        "public_chunks": public_chunks_path,
        "public_vectors": public_vectors_path,
        "public_manifest": public_manifest_path,
        "snapshot": snapshot_path,
        "allowlist": allowlist_path,
    }


def prepare_artifacts(fixture, scope):
    if scope == "full":
        chunks_path = fixture["full_chunks"]
        vectors_path = fixture["full_vectors"]
        manifest_path = fixture["full_manifest"]
        allowlist_path = None
    else:
        chunks_path = fixture["public_chunks"]
        vectors_path = fixture["public_vectors"]
        manifest_path = fixture["public_manifest"]
        allowlist_path = fixture["allowlist"]

    manifest = make_manifest(
        scope=scope,
        chunks_path=chunks_path,
        embeddings_path=vectors_path,
        snapshot_path=fixture["snapshot"],
        project_root=fixture["root"],
        allowlist_path=allowlist_path,
    )

    write_json(manifest_path, manifest)

    return {
        "scope": scope,
        "chunks_path": chunks_path,
        "embeddings_path": vectors_path,
        "manifest_path": manifest_path,
        "expected_chunks": fixture["chunks"],
        "config": E5Config(),
        "snapshot_integrity_path": fixture["snapshot"],
        "project_root": fixture["root"],
        "allowed_document_ids": (
            {
                "synthetic-document-001",
                "synthetic-document-002",
            }
            if scope == "public"
            else None
        ),
        "allowlist_path": allowlist_path,
    }


def verify(prepared):
    return verify_embedding_artifacts(**prepared)

def stage_embeddings(prepared, staging_dir):
    canonical_path = prepared["embeddings_path"]
    staging_dir.mkdir(parents=True, exist_ok=True)

    staged_path = staging_dir / "embeddings.tmp.npy"
    staged_path.write_bytes(canonical_path.read_bytes())
    canonical_path.unlink()

    prepared["embeddings_path"] = staged_path
    prepared["manifest_embeddings_path"] = canonical_path

    return staged_path, canonical_path

# ---------------------------------------------------------------------
# Successful verification
# ---------------------------------------------------------------------

@pytest.mark.parametrize("scope", ["full", "public"])
def test_verifier_accepts_valid_artifacts(artifact_fixture, scope):
    prepared = prepare_artifacts(artifact_fixture, scope)

    result = verify(prepared)

    assert result["scope"] == scope
    assert result["chunk_count"] == 3
    assert result["shape"] == [3, 384]
    assert result["dtype"] == "float32"
    assert result["max_abs_norm_error"] == 0.0

@pytest.mark.parametrize("scope", ["full", "public"])
def test_verifier_returns_original_summary_keys(artifact_fixture, scope):
    prepared = prepare_artifacts(artifact_fixture, scope)

    result = verify(prepared)

    assert set(result) == {
        "scope",
        "chunk_count",
        "shape",
        "dtype",
        "vector_sha256",
        "chunk_id_sequence_sha256",
        "max_abs_norm_error",
    }

@pytest.mark.parametrize("scope", ["full", "public"])
def test_loader_returns_verified_artifacts(artifact_fixture, scope):
    prepared = prepare_artifacts(artifact_fixture, scope)

    vectors, chunk_ids, manifest = load_verified_embedding_artifacts(
        **prepared
    )

    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert chunk_ids == [
        "synthetic-chunk-001",
        "synthetic-chunk-002",
        "synthetic-chunk-003",
    ]
    assert manifest["scope"] == scope
    assert manifest["chunk_ids"] == chunk_ids

@pytest.mark.parametrize("scope", ["full", "public"])
def test_loader_returns_read_only_vectors(artifact_fixture, scope):
    prepared = prepare_artifacts(artifact_fixture, scope)

    vectors, _, _ = load_verified_embedding_artifacts(**prepared)

    assert vectors.flags.writeable is False
    with pytest.raises(ValueError):
        vectors[0, 0] = 0.5


@pytest.mark.parametrize("scope", ["full", "public"])
def test_loader_preserves_canonical_chunk_order(artifact_fixture, scope):
    prepared = prepare_artifacts(artifact_fixture, scope)

    _, chunk_ids, manifest = load_verified_embedding_artifacts(**prepared)

    expected_ids = [
        chunk.chunk_id
        for chunk in prepared["expected_chunks"]
    ]

    assert chunk_ids == expected_ids
    assert manifest["chunk_ids"] == expected_ids

@pytest.mark.parametrize("scope", ["full", "public"])
def test_loader_returns_data_matching_verified_manifest(
    artifact_fixture,
    scope,
):
    prepared = prepare_artifacts(artifact_fixture, scope)

    summary = verify(prepared)

    vectors, chunk_ids, manifest = load_verified_embedding_artifacts(
        **prepared
    )

    assert vectors.shape == tuple(summary["shape"])
    assert str(vectors.dtype) == summary["dtype"]
    assert chunk_ids == manifest["chunk_ids"]
    assert len(chunk_ids) == summary["chunk_count"]
    assert manifest["scope"] == summary["scope"]

def test_verifier_keeps_default_embeddings_path_when_parameter_omitted(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")

    assert "manifest_embeddings_path" not in prepared

    result = verify(prepared)

    assert result["scope"] == "full"
    assert result["chunk_count"] == 3


def test_verifier_accepts_staged_embeddings_with_canonical_manifest_path(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")

    staged_path, canonical_path = stage_embeddings(
        prepared,
        prepared["project_root"] / "staging" / "temporary",
    )

    assert staged_path.is_file()
    assert not canonical_path.exists()

    result = verify(prepared)

    assert result["scope"] == "full"
    assert result["shape"] == [3, 384]
    assert result["dtype"] == "float32"

def test_verifier_rejects_different_manifest_embeddings_path(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")

    stage_embeddings(
        prepared,
        prepared["project_root"] / "staging" / "temporary",
    )

    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["vectors"]["file"] = (
        "artifacts/embeddings/full/different.npy"
    )
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError, match="Manifest vector file"):
        verify(prepared)


def test_verifier_rejects_canonical_embeddings_path_outside_project(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")

    stage_embeddings(
        prepared,
        prepared["project_root"] / "staging" / "temporary",
    )

    prepared["manifest_embeddings_path"] = (
        prepared["project_root"].parent / "outside" / "embeddings.npy"
    )

    with pytest.raises(ValueError):
        verify(prepared)

@pytest.mark.parametrize("mutation", ["hash", "shape", "dtype"])
def test_verifier_rejects_invalid_staged_embeddings(
    artifact_fixture,
    mutation,
):
    prepared = prepare_artifacts(artifact_fixture, "full")

    staged_path, _ = stage_embeddings(
        prepared,
        prepared["project_root"] / "staging" / "temporary",
    )

    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )

    if mutation == "hash":
        staged_path.write_bytes(staged_path.read_bytes() + b"tampered")

    else:
        vectors = np.load(staged_path, allow_pickle=False)

        if mutation == "shape":
            vectors = vectors[:, :10]
        else:
            vectors = vectors.astype(np.float64)

        np.save(staged_path, vectors, allow_pickle=False)

        # Update metadata so verification reaches the actual
        # vector shape or dtype validation.
        manifest["vectors"]["sha256"] = file_sha256(staged_path)
        manifest["vectors"]["shape"] = list(vectors.shape)
        manifest["vectors"]["dtype"] = str(vectors.dtype)
        write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)

# ---------------------------------------------------------------------
# Manifest schema and identity
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutation",
    ["missing_key", "unexpected_key"],
)
def test_verifier_rejects_invalid_top_level_keys(
    artifact_fixture,
    mutation,
):
    prepared = prepare_artifacts(artifact_fixture, "full")
    path = prepared["manifest_path"]
    manifest = json.loads(path.read_text(encoding="utf-8"))

    if mutation == "missing_key":
        del manifest["run_id"]
    else:
        manifest["unexpected"] = "not allowed"

    write_json(path, manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_wrong_scope(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["scope"] = "public"
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_model_mismatch(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["model"]["revision"] = "0" * 40
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_encoding_mismatch(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["encoding"]["passage_prefix"] = "wrong: "
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_environment_with_missing_key(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    del manifest["environment"]["numpy"]
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


# ---------------------------------------------------------------------
# Snapshot and corpus integrity
# ---------------------------------------------------------------------

def test_verifier_rejects_snapshot_mismatch(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["snapshot_files"][0]["sha256"] = "b" * 64
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)

def test_verifier_accepts_shuffled_snapshot_files(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )

    manifest["snapshot_files"].reverse()
    write_json(prepared["manifest_path"], manifest)

    result = verify(prepared)

    assert result["scope"] == "full"

def test_verifier_rejects_duplicate_and_missing_snapshot_names(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )

    manifest["snapshot_files"].pop()
    manifest["snapshot_files"].append(
        dict(manifest["snapshot_files"][0])
    )
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)

def test_verifier_rejects_unexpected_tenth_snapshot_entry(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )

    manifest["snapshot_files"].append(
        {
            "name": "unexpected-file.json",
            "size": 1,
            "sha256": "0" * 64,
        }
    )
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)

def test_verifier_rejects_chunk_id_order_mismatch(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["chunk_ids"].reverse()
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_chunk_count_mismatch(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["corpus"]["chunk_count"] = 999
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_modified_chunks_file(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    prepared["chunks_path"].write_text(
        '{"synthetic":"tampered"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify(prepared)


# ---------------------------------------------------------------------
# Public-scope allowlist enforcement
# ---------------------------------------------------------------------

def test_public_verification_requires_allowlist(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "public")
    prepared["allowlist_path"] = None

    with pytest.raises(ValueError):
        verify(prepared)


def test_public_verification_rejects_non_allowlisted_document(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "public")
    prepared["allowed_document_ids"] = {
        "synthetic-document-001"
    }

    with pytest.raises(ValueError):
        verify(prepared)


def test_public_verification_rejects_modified_allowlist(
    artifact_fixture,
):
    prepared = prepare_artifacts(artifact_fixture, "public")
    prepared["allowlist_path"].write_text(
        '{"document_ids":[]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify(prepared)


def test_full_verification_rejects_allowlist_arguments(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    prepared["allowed_document_ids"] = {"synthetic-document-001"}

    with pytest.raises(ValueError):
        verify(prepared)


# ---------------------------------------------------------------------
# Vector integrity
# ---------------------------------------------------------------------

def test_verifier_rejects_modified_vector_file(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")

    vectors = np.load(
        prepared["embeddings_path"],
        allow_pickle=False,
    )
    vectors[0, 0] = 0.5
    np.save(
        prepared["embeddings_path"],
        vectors,
        allow_pickle=False,
    )

    with pytest.raises(ValueError):
        verify(prepared)

def test_loader_rejects_modified_vector_file(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")

    vectors = np.load(
        prepared["embeddings_path"],
        allow_pickle=False,
    )
    vectors[0, 0] = 0.5
    np.save(
        prepared["embeddings_path"],
        vectors,
        allow_pickle=False,
    )

    with pytest.raises(
        ValueError,
        match="Saved vector file hash does not match manifest",
    ):
        load_verified_embedding_artifacts(**prepared)

def test_loader_rejects_corrupted_vector_bytes(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")

    prepared["embeddings_path"].write_bytes(b"not a valid numpy file")

    with pytest.raises(
        ValueError,
        match="Saved vector file hash does not match manifest",
    ):
        load_verified_embedding_artifacts(**prepared)

def test_verifier_rejects_wrong_norm_metadata(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["validation"]["max_abs_norm_error"] = 0.5
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


def test_verifier_rejects_wrong_vector_shape_metadata(artifact_fixture):
    prepared = prepare_artifacts(artifact_fixture, "full")
    manifest = json.loads(
        prepared["manifest_path"].read_text(encoding="utf-8")
    )
    manifest["vectors"]["shape"] = [3, 100]
    write_json(prepared["manifest_path"], manifest)

    with pytest.raises(ValueError):
        verify(prepared)


# ---------------------------------------------------------------------
# Transactional publisher
# ---------------------------------------------------------------------

def test_publisher_creates_all_outputs(tmp_path):
    temporary_paths = []
    final_paths = []

    for name in ("chunks.jsonl", "embeddings.npy", "manifest.json"):
        temporary = tmp_path / f"{name}.tmp"
        final = tmp_path / name

        temporary.write_text(f"new {name}", encoding="utf-8")

        temporary_paths.append(temporary)
        final_paths.append(final)

    publish_artifacts(
        tuple(temporary_paths),
        tuple(final_paths),
    )

    for final in final_paths:
        assert final.is_file()
        assert final.read_text(encoding="utf-8").startswith("new ")

    for temporary in temporary_paths:
        assert not temporary.exists()


def test_publisher_refuses_existing_outputs_without_overwrite(tmp_path):
    temporary = tmp_path / "artifact.tmp"
    final = tmp_path / "artifact.bin"

    temporary.write_text("new", encoding="utf-8")
    final.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        publish_artifacts(
            (temporary,),
            (final,),
        )

    assert final.read_text(encoding="utf-8") == "original"
    assert temporary.read_text(encoding="utf-8") == "new"


def test_publisher_overwrites_existing_outputs_when_allowed(tmp_path):
    temporary = tmp_path / "artifact.tmp"
    final = tmp_path / "artifact.bin"

    temporary.write_text("replacement", encoding="utf-8")
    final.write_text("original", encoding="utf-8")

    publish_artifacts(
        (temporary,),
        (final,),
        overwrite=True,
    )

    assert final.read_text(encoding="utf-8") == "replacement"
    assert not temporary.exists()


def test_publisher_rolls_back_after_simulated_failure(
    tmp_path,
    monkeypatch,
):
    temporary_one = tmp_path / "one.tmp"
    temporary_two = tmp_path / "two.tmp"

    final_one = tmp_path / "one.bin"
    final_two = tmp_path / "two.bin"

    temporary_one.write_text("new one", encoding="utf-8")
    temporary_two.write_text("new two", encoding="utf-8")

    final_one.write_text("original one", encoding="utf-8")
    final_two.write_text("original two", encoding="utf-8")

    original_replace = os.replace
    failure_triggered = False

    def fail_second_publish(source, destination):
        nonlocal failure_triggered

        if (
            Path(source) == temporary_two
            and not failure_triggered
        ):
            failure_triggered = True
            raise OSError("synthetic publishing failure")

        return original_replace(source, destination)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.artifacts.os.replace",
        fail_second_publish,
    )

    with pytest.raises(OSError, match="synthetic publishing failure"):
        publish_artifacts(
            (temporary_one, temporary_two),
            (final_one, final_two),
            overwrite=True,
        )

    assert final_one.read_text(encoding="utf-8") == "original one"
    assert final_two.read_text(encoding="utf-8") == "original two"


def test_publisher_rejects_missing_temporary_file(tmp_path):
    missing = tmp_path / "missing.tmp"
    final = tmp_path / "final.bin"

    with pytest.raises(FileNotFoundError):
        publish_artifacts(
            (missing,),
            (final,),
        )


def test_publisher_rejects_duplicate_final_paths(tmp_path):
    temporary_one = tmp_path / "one.tmp"
    temporary_two = tmp_path / "two.tmp"
    final = tmp_path / "final.bin"

    temporary_one.write_text("one", encoding="utf-8")
    temporary_two.write_text("two", encoding="utf-8")

    with pytest.raises(ValueError):
        publish_artifacts(
            (temporary_one, temporary_two),
            (final, final),
        )
