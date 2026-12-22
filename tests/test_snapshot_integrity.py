import hashlib
import json
from pathlib import Path

import pytest

from multilingual_rag.embeddings import E5Config
from multilingual_rag.embeddings.snapshot_integrity import (
    verify_snapshot_integrity,
)


APPROVED_FILES = {
    "config.json": b'{"model": "e5"}',
    "model.safetensors": b"model-weights",
    "modules.json": b"[]",
    "sentencepiece.bpe.model": b"sentencepiece",
    "sentence_bert_config.json": b"{}",
    "special_tokens_map.json": b"{}",
    "tokenizer.json": b'{"tokenizer": true}',
    "tokenizer_config.json": b"{}",
    "1_Pooling/config.json": b'{"word_embedding_dimension": 384}',
}


def make_manifest(**overrides):
    files = {}

    for filename, content in APPROVED_FILES.items():
        files[filename] = {
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    manifest = {
        "model_name": E5Config().model_name,
        "revision": E5Config().revision,
        "algorithm": "sha256",
        "files": files,
    }

    manifest.update(overrides)
    return manifest


def write_snapshot(snapshot_dir):
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    for filename, content in APPROVED_FILES.items():
        file_path = snapshot_dir / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)


def write_manifest(path, manifest):
    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_valid_snapshot_passes(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    write_manifest(manifest_path, make_manifest())

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    assert result["files_checked"] == 9
    assert result["passed"] == 9
    assert result["failed"] == 0
    assert result["failures"] == []
    assert result["algorithm"] == "sha256"

def test_nested_pooling_config_is_verified(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    write_manifest(manifest_path, make_manifest())

    pooling_path = snapshot_dir / "1_Pooling" / "config.json"
    pooling_path.write_bytes(b"modified pooling config")

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "1_Pooling/config.json"
    )

    assert "sha256_mismatch" in failure["issues"]
    assert "size_mismatch" in failure["issues"]

def test_simulated_symbolic_link_hashes_resolved_target(
    tmp_path,
    monkeypatch,
):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    write_manifest(manifest_path, make_manifest())

    snapshot_file = snapshot_dir / "config.json"
    blob_path = tmp_path / "correct_blob.json"

    snapshot_file.write_bytes(b"incorrect snapshot content")
    blob_path.write_bytes(APPROVED_FILES["config.json"])

    original_resolve = Path.resolve

    def simulated_resolve(path, strict=False):
        if path == snapshot_file:
            return blob_path

        return original_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", simulated_resolve)

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    assert result["failed"] == 0
    assert result["passed"] == 9
    assert result["failures"] == []

    blob_path.write_bytes(b"modified blob content")

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert "sha256_mismatch" in failure["issues"]
    assert "size_mismatch" in failure["issues"]

def test_modified_file_is_reported(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    write_manifest(manifest_path, make_manifest())

    (snapshot_dir / "config.json").write_bytes(b"modified")

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert "sha256_mismatch" in failure["issues"]
    assert "size_mismatch" in failure["issues"]


def test_missing_file_is_reported(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    write_manifest(manifest_path, make_manifest())

    (snapshot_dir / "config.json").unlink()

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert failure["issues"] == ["file_missing"]


def test_incorrect_expected_size_is_reported(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    manifest["files"]["config.json"]["size"] += 1
    write_manifest(manifest_path, manifest)

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert failure["issues"] == ["size_mismatch"]


def test_incorrect_expected_hash_is_reported(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    manifest["files"]["config.json"]["sha256"] = "0" * 64
    write_manifest(manifest_path, manifest)

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert failure["issues"] == ["sha256_mismatch"]


def test_missing_approved_manifest_entry_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    del manifest["files"]["config.json"]
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="exactly the nine"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)

@pytest.mark.parametrize(
    "filename",
    [
        "../outside.json",
        "nested/config.json",
        "1_Pooling/../config.json",
        r"..\outside.json",
        r"1_Pooling\config.json",
    ],
)
def test_unapproved_manifest_filename_is_rejected(tmp_path, filename):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    manifest["files"][filename] = {
        "size": 1,
        "sha256": "0" * 64,
    }
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="invalid filename"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)


def test_absolute_manifest_filename_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    absolute_filename = str(tmp_path / "outside.json")
    manifest["files"][absolute_filename] = {
        "size": 1,
        "sha256": "0" * 64,
    }
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="invalid filename"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)

def test_invalid_hash_format_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    manifest["files"]["config.json"]["sha256"] = "invalid"
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="Invalid SHA-256"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)


def test_wrong_model_revision_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest(revision="0" * 40)
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="revision"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)


def test_symbolic_link_target_is_verified(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest_path = tmp_path / "manifest.json"

    write_snapshot(snapshot_dir)
    manifest = make_manifest()
    write_manifest(manifest_path, manifest)

    original = snapshot_dir / "config.json"
    target = tmp_path / "outside.json"
    target.write_bytes(original.read_bytes())
    original.unlink()

    try:
        original.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable on this system")

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    assert result["failed"] == 0
    assert result["passed"] == 9
    assert result["failures"] == []

    target.write_bytes(b"modified target")

    result = verify_snapshot_integrity(snapshot_dir, manifest_path)

    failure = next(
        item for item in result["failures"]
        if item["file"] == "config.json"
    )

    assert "sha256_mismatch" in failure["issues"]
    assert "size_mismatch" in failure["issues"]


def test_missing_snapshot_directory_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="Snapshot directory"):
        verify_snapshot_integrity(
            tmp_path / "missing",
            tmp_path / "manifest.json",
        )


def test_missing_manifest_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="manifest"):
        verify_snapshot_integrity(
            snapshot_dir,
            tmp_path / "missing.json",
        )


def test_invalid_json_manifest_is_rejected(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid}", encoding="utf-8")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        verify_snapshot_integrity(snapshot_dir, manifest_path)
