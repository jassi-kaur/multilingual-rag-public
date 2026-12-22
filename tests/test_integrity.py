
import hashlib
import json
import re

import pytest

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.integrity import (
    CHUNK_ID_HASH_METHOD,
    EXPECTED_SNAPSHOT_FILES,
    environment_versions,
    load_snapshot_integrity_record,
    sha256_chunk_ids,
    sha256_file,
    validate_sha256,
)


VALID_SHA256 = "a" * 64
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


# ---------------------------------------------------------------------
# SHA-256 validation
# ---------------------------------------------------------------------

def test_validate_sha256_accepts_valid_lowercase_digest():
    assert validate_sha256(VALID_SHA256, "test_digest") == VALID_SHA256


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "A" * 64,
        None,
        123,
    ],
)
def test_validate_sha256_rejects_invalid_digest(value):
    with pytest.raises((TypeError, ValueError)):
        validate_sha256(value, "test_digest")


# ---------------------------------------------------------------------
# File hashing
# ---------------------------------------------------------------------

def test_sha256_file_matches_known_digest(tmp_path):
    file_path = tmp_path / "sample.bin"
    content = b"synthetic integrity fixture"
    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert sha256_file(file_path) == expected


def test_sha256_file_handles_empty_file(tmp_path):
    file_path = tmp_path / "empty.bin"
    file_path.write_bytes(b"")

    assert sha256_file(file_path) == hashlib.sha256(b"").hexdigest()


def test_sha256_file_rejects_missing_file(tmp_path):
    missing_path = tmp_path / "missing.bin"

    with pytest.raises(FileNotFoundError):
        sha256_file(missing_path)


# ---------------------------------------------------------------------
# Ordered chunk-ID hashing
# ---------------------------------------------------------------------

def test_sha256_chunk_ids_matches_expected_encoding():
    chunk_ids = ["chunk-001", "chunk-002", "chunk-003"]
    encoded = "\n".join(chunk_ids).encode("utf-8")
    expected = hashlib.sha256(encoded).hexdigest()

    assert sha256_chunk_ids(chunk_ids) == expected


def test_sha256_chunk_ids_is_order_sensitive():
    first_order = ["chunk-001", "chunk-002", "chunk-003"]
    second_order = ["chunk-002", "chunk-001", "chunk-003"]

    assert sha256_chunk_ids(first_order) != sha256_chunk_ids(second_order)


def test_sha256_chunk_ids_is_deterministic():
    chunk_ids = ["chunk-001", "chunk-002"]

    assert sha256_chunk_ids(chunk_ids) == sha256_chunk_ids(chunk_ids)


@pytest.mark.parametrize(
    "chunk_ids",
    [
        None,
        "chunk-001",
        ("chunk-001", "chunk-002"),
        ["chunk-001", 123],
        ["chunk-001", None],
    ],
)
def test_sha256_chunk_ids_rejects_invalid_input(chunk_ids):
    with pytest.raises((TypeError, ValueError)):
        sha256_chunk_ids(chunk_ids)


def test_chunk_id_hash_method_is_defined():
    assert isinstance(CHUNK_ID_HASH_METHOD, str)
    assert CHUNK_ID_HASH_METHOD.strip()


# ---------------------------------------------------------------------
# Snapshot-integrity manifest fixtures
# ---------------------------------------------------------------------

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


def write_snapshot_manifest(tmp_path, manifest):
    manifest_path = tmp_path / "snapshot_integrity.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def test_snapshot_manifest_loads_valid_record(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    result = load_snapshot_integrity_record(manifest_path, config)

    assert isinstance(result, dict)
    assert "files" in result
    assert "model_safetensors_sha256" in result
    assert len(result["files"]) == len(EXPECTED_SNAPSHOT_FILES)

    returned_names = [record["name"] for record in result["files"]]
    assert returned_names == sorted(EXPECTED_SNAPSHOT_FILES)

    assert result["model_safetensors_sha256"] == VALID_SHA256


def test_snapshot_manifest_rejects_unexpected_top_level_key(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["unexpected"] = "not allowed"
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_missing_top_level_key(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    del manifest["algorithm"]
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_missing_snapshot_file(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["files"].pop(next(iter(manifest["files"])))
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_unexpected_snapshot_file(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["files"]["unexpected.bin"] = {
        "size": 0,
        "sha256": VALID_SHA256,
    }
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


@pytest.mark.parametrize("invalid_size", [-1, True, 1.5, "10"])
def test_snapshot_manifest_rejects_invalid_file_size(
    tmp_path,
    invalid_size,
):
    config = E5Config()
    manifest = make_snapshot_manifest()

    first_filename = next(iter(manifest["files"]))
    manifest["files"][first_filename]["size"] = invalid_size

    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


@pytest.mark.parametrize(
    "invalid_digest",
    [
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "A" * 64,
    ],
)
def test_snapshot_manifest_rejects_invalid_file_digest(
    tmp_path,
    invalid_digest,
):
    config = E5Config()
    manifest = make_snapshot_manifest()

    first_filename = next(iter(manifest["files"]))
    manifest["files"][first_filename]["sha256"] = invalid_digest

    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_unexpected_file_record_key(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()

    first_filename = next(iter(manifest["files"]))
    manifest["files"][first_filename]["unexpected"] = "not allowed"

    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_model_name_mismatch(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["model_name"] = "another-model"
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_revision_mismatch(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["revision"] = "0" * 40
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_invalid_algorithm(tmp_path):
    config = E5Config()
    manifest = make_snapshot_manifest()
    manifest["algorithm"] = "md5"
    manifest_path = write_snapshot_manifest(tmp_path, manifest)

    with pytest.raises((TypeError, ValueError)):
        load_snapshot_integrity_record(manifest_path, config)


def test_snapshot_manifest_rejects_missing_file(tmp_path):
    config = E5Config()
    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_snapshot_integrity_record(missing_path, config)


# ---------------------------------------------------------------------
# Environment versions
# ---------------------------------------------------------------------

def test_environment_versions_contains_required_versions():
    versions = environment_versions()

    assert isinstance(versions, dict)
    assert versions

    for package_name in (
        "python",
        "numpy",
        "sentence_transformers",
        "torch",
        "transformers",
    ):
        assert package_name in versions
        assert isinstance(versions[package_name], str)
        assert versions[package_name].strip()


def test_environment_versions_are_deterministic():
    first = environment_versions()
    second = environment_versions()

    assert first == second
