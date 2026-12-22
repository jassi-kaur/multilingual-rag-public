
import json
from pathlib import Path
import numpy as np
import pytest

import multilingual_rag.embeddings.encode_public_corpus as public_encoder
from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    PageDiagnostics,
)


def _make_chunk() -> ChunkMetadata:
    document_id = "doc_" + "a" * 64
    text = "Synthetic public test text."

    identity = {
        "page_number": 1,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
    }

    return ChunkMetadata(
        chunk_id=generate_chunk_id(document_id, identity),
        document_id=document_id,
        source="synthetic-test",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        text=text,
        token_count=5,
        page_diagnostics=PageDiagnostics(
            classification="TEXT",
            character_count=len(text),
            low_text=True,
            contains_images=False,
            ocr_candidate=False,
            review_recommended=True,
        ),
    )


@pytest.fixture
def valid_public_artifacts(tmp_path, monkeypatch):
    project_root = tmp_path
    output_dir = project_root / "artifacts" / "embeddings" / "public"
    output_dir.mkdir(parents=True)

    chunks_path = output_dir / "chunks.public.jsonl"
    embeddings_path = output_dir / "embeddings.npy"
    manifest_path = output_dir / "manifest.json"
    allowlist_path = (
        project_root
        / "datasets"
        / "evaluation"
        / "public_document_allowlist.json"
    )
    allowlist_path.parent.mkdir(parents=True)

    allowlist_path.write_text(
        '{"documents":[]}\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(public_encoder, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(public_encoder, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        public_encoder,
        "PUBLIC_CHUNKS_PATH",
        chunks_path,
    )
    monkeypatch.setattr(
        public_encoder,
        "EMBEDDINGS_PATH",
        embeddings_path,
    )
    monkeypatch.setattr(
        public_encoder,
        "MANIFEST_PATH",
        manifest_path,
    )
    monkeypatch.setattr(
        public_encoder,
        "ALLOWLIST_PATH",
        allowlist_path,
    )

    snapshot_files = [
        {
            "name": f"synthetic-file-{index}.json",
            "size": index,
            "sha256": f"{index:064x}",
        }
        for index in range(9)
    ]

    monkeypatch.setattr(
        public_encoder,
        "_load_snapshot_integrity",
        lambda: {
            "model_safetensors_sha256": "b" * 64,
            "files": snapshot_files,
        },
    )

    chunk = _make_chunk()
    expected_chunks = [chunk]
    allowed_document_ids = {chunk.document_id}
    config = E5Config()

    raw_line = json.dumps(
        chunk.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    chunks_path.write_bytes(raw_line + b"\n")

    vectors = np.zeros((1, config.embedding_dimension), dtype=np.float32)
    vectors[0, 0] = 1.0

    np.save(
        embeddings_path,
        vectors,
        allow_pickle=False,
    )

    manifest = public_encoder.build_public_manifest(
        expected_chunks,
        vectors,
        chunks_path,
        public_encoder.sha256_file(chunks_path),
        embeddings_path,
        allowlist_path,
        [{"document_id": chunk.document_id}],
        config,
    )

    manifest["vectors"]["sha256"] = public_encoder.sha256_file(
        embeddings_path
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return {
        "chunks_path": chunks_path,
        "embeddings_path": embeddings_path,
        "manifest_path": manifest_path,
        "expected_chunks": expected_chunks,
        "allowed_document_ids": allowed_document_ids,
        "config": config,
        "manifest": manifest,
    }


def _verify(artifacts):
    return public_encoder.verify_public_artifacts(
        artifacts["chunks_path"],
        artifacts["embeddings_path"],
        artifacts["manifest_path"],
        artifacts["expected_chunks"],
        artifacts["allowed_document_ids"],
        artifacts["config"],
    )


def _write_manifest(artifacts):
    artifacts["manifest_path"].write_text(
        json.dumps(
            artifacts["manifest"],
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def test_accepts_valid_public_artifact_set(valid_public_artifacts):
    result = _verify(valid_public_artifacts)

    assert result["chunk_count"] == 1
    assert result["shape"] == [1, 384]
    assert result["dtype"] == "float32"
    assert result["max_abs_norm_error"] <= (
        public_encoder.NORM_ATOL
    )


def test_rejects_unexpected_top_level_manifest_field(
    valid_public_artifacts,
):
    valid_public_artifacts["manifest"]["private_metadata"] = {
        "unexpected": True
    }
    _write_manifest(valid_public_artifacts)

    with pytest.raises(ValueError, match="unexpected structure"):
        _verify(valid_public_artifacts)


def test_rejects_unexpected_nested_manifest_field(
    valid_public_artifacts,
):
    valid_public_artifacts["manifest"]["corpus"]["private_path"] = (
        "datasets/processed/metadata/chunks.jsonl"
    )
    _write_manifest(valid_public_artifacts)

    with pytest.raises(ValueError, match="corpus structure"):
        _verify(valid_public_artifacts)



def test_rejects_chunk_metadata_mismatch_with_matching_ids(
    valid_public_artifacts,
):
    # Read the existing public record.
    record = json.loads(
        valid_public_artifacts["chunks_path"].read_text(
            encoding="utf-8"
        )
    )

    # Change metadata while keeping the chunk and document IDs unchanged.
    record["token_count"] += 1

    valid_public_artifacts["chunks_path"].write_text(
        json.dumps(record, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Update the hash so verification reaches the record-level comparison.
    valid_public_artifacts["manifest"]["corpus"]["chunks_file_sha256"] = (
        public_encoder.sha256_file(
            valid_public_artifacts["chunks_path"]
        )
    )
    _write_manifest(valid_public_artifacts)

    with pytest.raises(
        ValueError,
        match="does not match expected metadata",
    ):
        _verify(valid_public_artifacts)

def test_publish_artifacts_refuses_overwrite_without_permission(
    tmp_path,
):
    final_paths = (
        tmp_path / "chunks.public.jsonl",
        tmp_path / "embeddings.npy",
        tmp_path / "manifest.json",
    )
    temporary_paths = (
        tmp_path / "new-chunks.jsonl",
        tmp_path / "new-embeddings.npy",
        tmp_path / "new-manifest.json",
    )

    original_contents = []
    for path in final_paths:
        path.write_bytes(b"original")
        original_contents.append(path.read_bytes())

    for path in temporary_paths:
        path.write_bytes(b"replacement")

    with pytest.raises(FileExistsError, match="overwrite"):
        public_encoder._publish_artifacts(
            temporary_paths,
            final_paths,
            overwrite=False,
        )

    assert [
        path.read_bytes() for path in final_paths
    ] == original_contents

    assert all(path.exists() for path in temporary_paths)


def test_publish_artifacts_restores_originals_after_failure(
    tmp_path,
    monkeypatch,
):
    final_paths = (
        tmp_path / "chunks.public.jsonl",
        tmp_path / "embeddings.npy",
        tmp_path / "manifest.json",
    )
    temporary_paths = (
        tmp_path / "new-chunks.jsonl",
        tmp_path / "new-embeddings.npy",
        tmp_path / "new-manifest.json",
    )

    original_contents = []
    for index, path in enumerate(final_paths):
        content = f"original-{index}".encode()
        path.write_bytes(content)
        original_contents.append(content)

    for index, path in enumerate(temporary_paths):
        path.write_bytes(f"replacement-{index}".encode())

    original_replace = Path.replace
    failure_triggered = False

    def fail_second_publish(self, target):
        nonlocal failure_triggered

        if (
            self == temporary_paths[1]
            and Path(target) == final_paths[1]
            and not failure_triggered
        ):
            failure_triggered = True
            raise OSError("simulated publication failure")

        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_second_publish)

    with pytest.raises(
        OSError,
        match="simulated publication failure",
    ):
        public_encoder._publish_artifacts(
            temporary_paths,
            final_paths,
            overwrite=True,
        )

    assert failure_triggered
    assert [
        path.read_bytes() for path in final_paths
    ] == original_contents