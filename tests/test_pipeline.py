import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import multilingual_rag.ingestion.pipeline as pipeline


@pytest.fixture
def pipeline_environment(tmp_path, monkeypatch):
    documents_dir = tmp_path / "documents"
    nested_dir = documents_dir / "nested"
    nested_dir.mkdir(parents=True)

    pdf_paths = [
        documents_dir / "zebra.pdf",
        documents_dir / "alpha.pdf",
        nested_dir / "beta.pdf",
    ]

    for path in pdf_paths:
        path.write_bytes(b"synthetic PDF placeholder")

    sources_path = tmp_path / "sources.json"
    sources_path.write_text("{}", encoding="utf-8")

    manifest_path = tmp_path / "output" / "manifest.json"
    output_dir = tmp_path / "output" / "metadata"

    manifest_records = [
        {"document_id": "doc_" + str(index) * 64}
        for index in range(1, 4)
    ]

    enriched_documents = []
    enrichment_calls = []
    validation_calls = []
    storage_calls = []
    manifest_write_calls = []

    for index in range(3):
        enriched_documents.append(
            {
                "document": SimpleNamespace(
                    document_id=f"doc_{index + 1}",
                ),
                "chunks": [],
            }
        )

    def fake_build_manifest(documents_dir, sources_path):
        return manifest_records

    def fake_build_enriched_document(
        pdf_path,
        manifest_records,
        tokenizer_adapter,
        sort=False,
    ):
        enrichment_calls.append(
            (Path(pdf_path), manifest_records, tokenizer_adapter, sort)
        )
        return enriched_documents[len(enrichment_calls) - 1]

    def fake_validate_corpus_metadata(
        documents,
        chunks,
        manifest_records,
    ):
        validation_calls.append(
            (documents, chunks, manifest_records)
        )

    def fake_write_metadata(
        enriched_documents,
        output_dir,
        overwrite=False,
    ):
        storage_calls.append((enriched_documents, output_dir, overwrite))
        return {
            "documents": Path(output_dir) / "documents.jsonl",
            "chunks": Path(output_dir) / "chunks.jsonl",
        }

    def fake_write_manifest(records, output_path):
        manifest_write_calls.append((records, output_path))

    monkeypatch.setattr(
        pipeline,
        "build_corpus_manifest",
        fake_build_manifest,
    )
    monkeypatch.setattr(
        pipeline,
        "build_enriched_document",
        fake_build_enriched_document,
    )
    monkeypatch.setattr(
        pipeline,
        "validate_corpus_metadata",
        fake_validate_corpus_metadata,
    )
    monkeypatch.setattr(
        pipeline,
        "write_corpus_metadata_jsonl",
        fake_write_metadata,
    )
    monkeypatch.setattr(
        pipeline,
        "write_corpus_manifest",
        fake_write_manifest,
    )

    return {
        "documents_dir": documents_dir,
        "sources_path": sources_path,
        "manifest_path": manifest_path,
        "output_dir": output_dir,
        "tokenizer_adapter": object(),
        "manifest_records": manifest_records,
        "enriched_documents": enriched_documents,
        "enrichment_calls": enrichment_calls,
        "validation_calls": validation_calls,
        "storage_calls": storage_calls,
        "manifest_write_calls": manifest_write_calls,
    }


def test_run_ingestion_processes_nested_pdfs_deterministically(
    pipeline_environment,
):
    env = pipeline_environment

    result = pipeline.run_ingestion(
        documents_dir=env["documents_dir"],
        sources_path=env["sources_path"],
        manifest_path=env["manifest_path"],
        output_dir=env["output_dir"],
        tokenizer_adapter=env["tokenizer_adapter"],
    )

    processed_paths = [
        call[0].relative_to(env["documents_dir"]).as_posix()
        for call in env["enrichment_calls"]
    ]

    assert processed_paths == [
        "alpha.pdf",
        "nested/beta.pdf",
        "zebra.pdf",
    ]

    assert len(env["enrichment_calls"]) == 3
    assert len(env["validation_calls"]) == 1
    assert len(env["storage_calls"]) == 1
    assert len(env["manifest_write_calls"]) == 1

    assert result["document_count"] == 3
    assert result["chunk_count"] == 0
    assert result["manifest_path"] == env["manifest_path"]
    assert result["documents_path"] == (
        env["output_dir"] / "documents.jsonl"
    )
    assert result["chunks_path"] == env["output_dir"] / "chunks.jsonl"


def test_run_ingestion_validates_before_writing(pipeline_environment):
    env = pipeline_environment

    def reject_corpus(**kwargs):
        raise ValueError("synthetic validation failure")

    original_validate = pipeline.validate_corpus_metadata
    pipeline.validate_corpus_metadata = reject_corpus

    try:
        with pytest.raises(
            ValueError,
            match="synthetic validation failure",
        ):
            pipeline.run_ingestion(
                documents_dir=env["documents_dir"],
                sources_path=env["sources_path"],
                manifest_path=env["manifest_path"],
                output_dir=env["output_dir"],
                tokenizer_adapter=env["tokenizer_adapter"],
            )
    finally:
        pipeline.validate_corpus_metadata = original_validate

    assert env["storage_calls"] == []
    assert env["manifest_write_calls"] == []


@pytest.mark.parametrize("existing_output", ["manifest", "documents", "chunks"])
def test_run_ingestion_refuses_existing_outputs_without_overwrite(
    pipeline_environment,
    existing_output,
):
    env = pipeline_environment

    if existing_output == "manifest":
        target = env["manifest_path"]
    else:
        filename = (
            "documents.jsonl"
            if existing_output == "documents"
            else "chunks.jsonl"
        )
        target = env["output_dir"] / filename

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("preserve existing content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        pipeline.run_ingestion(
            documents_dir=env["documents_dir"],
            sources_path=env["sources_path"],
            manifest_path=env["manifest_path"],
            output_dir=env["output_dir"],
            tokenizer_adapter=env["tokenizer_adapter"],
        )

    assert target.read_text(encoding="utf-8") == (
        "preserve existing content"
    )
    assert env["enrichment_calls"] == []
    assert env["storage_calls"] == []
    assert env["manifest_write_calls"] == []


def test_run_ingestion_rejects_overlapping_output_paths(
    pipeline_environment,
):
    env = pipeline_environment

    with pytest.raises(ValueError, match="output paths must be distinct"):
        pipeline.run_ingestion(
            documents_dir=env["documents_dir"],
            sources_path=env["sources_path"],
            manifest_path=env["output_dir"] / "documents.jsonl",
            output_dir=env["output_dir"],
            tokenizer_adapter=env["tokenizer_adapter"],
        )


def test_run_ingestion_rejects_invalid_boolean_options(
    pipeline_environment,
):
    env = pipeline_environment

    with pytest.raises(ValueError, match="sort must be a boolean"):
        pipeline.run_ingestion(
            documents_dir=env["documents_dir"],
            sources_path=env["sources_path"],
            manifest_path=env["manifest_path"],
            output_dir=env["output_dir"],
            tokenizer_adapter=env["tokenizer_adapter"],
            sort="false",
        )

    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        pipeline.run_ingestion(
            documents_dir=env["documents_dir"],
            sources_path=env["sources_path"],
            manifest_path=env["manifest_path"],
            output_dir=env["output_dir"],
            tokenizer_adapter=env["tokenizer_adapter"],
            overwrite="false",
        )

def test_run_ingestion_end_to_end_with_real_pdf_and_storage(tmp_path):
    import json
    import uuid

    import pymupdf

    from multilingual_rag.ingestion.chunk_config import ChunkConfig
    from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
    from multilingual_rag.ingestion.metadata_storage import (
        read_chunk_metadata,
        read_document_metadata,
    )

    project_root = Path(__file__).resolve().parents[1]
    test_root = project_root / f".pipeline-test-{uuid.uuid4().hex}"

    documents_dir = test_root / "documents"
    output_dir = test_root / "output" / "metadata"
    manifest_path = test_root / "output" / "manifest.json"
    sources_path = test_root / "sources.json"

    documents_dir.mkdir(parents=True)
    sources_path.write_text("{}", encoding="utf-8")

    try:
        pdf_path = documents_dir / "sample.pdf"

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "A synthetic multilingual retrieval document for pipeline testing.",
        )
        pdf.save(pdf_path)
        pdf.close()

        class IntegrationFakeTokenizer:
            is_fast = True
            model_max_length = 512

            def __call__(
                self,
                text,
                add_special_tokens=True,
                return_offsets_mapping=False,
                truncation=False,
            ):
                prefix = "passage: "
                text_offset = len(prefix) if text.startswith(prefix) else 0
                body = text[text_offset:]

                tokens = []
                offsets = []

                for index, character in enumerate(body):
                    if not character.isspace():
                        tokens.append(ord(character))
                        offsets.append(
                            (text_offset + index, text_offset + index + 1)
                        )

                if add_special_tokens:
                    tokens = [0] + tokens + [2]
                    if return_offsets_mapping:
                        offsets = [(0, 0)] + offsets + [(0, 0)]

                result = {"input_ids": tokens}

                if return_offsets_mapping:
                    result["offset_mapping"] = offsets

                return result

        tokenizer_adapter = TokenizerAdapter(
            IntegrationFakeTokenizer(),
            ChunkConfig(
                max_tokens=20,
                overlap_tokens=2,
            ),
        )

        result = pipeline.run_ingestion(
            documents_dir=documents_dir,
            sources_path=sources_path,
            manifest_path=manifest_path,
            output_dir=output_dir,
            tokenizer_adapter=tokenizer_adapter,
        )

        assert result["document_count"] == 1
        assert result["chunk_count"] > 0

        assert manifest_path.is_file()
        assert (output_dir / "documents.jsonl").is_file()
        assert (output_dir / "chunks.jsonl").is_file()

        manifest_records = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        documents = read_document_metadata(output_dir / "documents.jsonl")
        chunks = read_chunk_metadata(output_dir / "chunks.jsonl")

        assert len(manifest_records) == 1
        assert len(documents) == 1
        assert len(chunks) == result["chunk_count"]

        assert documents[0].document_id == (
            manifest_records[0]["document_id"]
        )
        assert documents[0].sha256 == manifest_records[0]["sha256"]
        assert documents[0].chunk_count == len(chunks)

        assert all(
            chunk.document_id == documents[0].document_id
            for chunk in chunks
        )

    finally:
        import shutil

        shutil.rmtree(test_root, ignore_errors=True)


@pytest.mark.parametrize("collision", ["sources", "pdf"])
def test_run_ingestion_rejects_output_paths_that_overwrite_inputs(
    pipeline_environment,
    collision,
):
    env = pipeline_environment

    if collision == "sources":
        manifest_path = env["sources_path"]
    else:
        manifest_path = env["documents_dir"] / "zebra.pdf"

    with pytest.raises(
        ValueError,
        match="must not overwrite corpus input files",
    ):
        pipeline.run_ingestion(
            documents_dir=env["documents_dir"],
            sources_path=env["sources_path"],
            manifest_path=manifest_path,
            output_dir=env["output_dir"],
            tokenizer_adapter=env["tokenizer_adapter"],
            overwrite=True,
        )

def test_run_ingestion_produces_identical_output_hashes_on_two_runs(tmp_path):
    import shutil
    import uuid

    import pymupdf

    from multilingual_rag.ingestion.chunk_config import ChunkConfig
    from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter

    project_root = Path(__file__).resolve().parents[1]
    test_root = project_root / f".determinism-test-{uuid.uuid4().hex}"

    documents_dir = test_root / "documents"
    sources_path = test_root / "sources.json"

    documents_dir.mkdir(parents=True)
    sources_path.write_text("{}", encoding="utf-8")

    try:
        pdf_path = documents_dir / "sample.pdf"

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "A synthetic multilingual retrieval document for determinism testing.",
        )
        pdf.save(pdf_path)
        pdf.close()

        class DeterminismFakeTokenizer:
            is_fast = True
            model_max_length = 512

            def __call__(
                self,
                text,
                add_special_tokens=True,
                return_offsets_mapping=False,
                truncation=False,
            ):
                prefix = "passage: "
                text_offset = len(prefix) if text.startswith(prefix) else 0
                body = text[text_offset:]

                tokens = []
                offsets = []

                for index, character in enumerate(body):
                    if not character.isspace():
                        tokens.append(ord(character))
                        offsets.append(
                            (text_offset + index, text_offset + index + 1)
                        )

                if add_special_tokens:
                    tokens = [0] + tokens + [2]
                    if return_offsets_mapping:
                        offsets = [(0, 0)] + offsets + [(0, 0)]

                result = {"input_ids": tokens}

                if return_offsets_mapping:
                    result["offset_mapping"] = offsets

                return result

        tokenizer_adapter = TokenizerAdapter(
            DeterminismFakeTokenizer(),
            ChunkConfig(max_tokens=20, overlap_tokens=2),
        )

        output_hashes = []

        for run_number in (1, 2):
            output_dir = test_root / f"run_{run_number}" / "metadata"
            manifest_path = test_root / f"run_{run_number}" / "manifest.json"

            pipeline.run_ingestion(
                documents_dir=documents_dir,
                sources_path=sources_path,
                manifest_path=manifest_path,
                output_dir=output_dir,
                tokenizer_adapter=tokenizer_adapter,
            )

            output_paths = {
                "manifest": manifest_path,
                "documents": output_dir / "documents.jsonl",
                "chunks": output_dir / "chunks.jsonl",
            }

            run_hashes = {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in output_paths.items()
            }

            output_hashes.append(run_hashes)

        assert output_hashes[0] == output_hashes[1], (
            "Pipeline outputs differ between independent runs: "
            f"{output_hashes[0]} != {output_hashes[1]}"
        )

    finally:
        shutil.rmtree(test_root, ignore_errors=True)

def test_list_document_provenance_reports_matched_and_missing(tmp_path):
    import json

    import pymupdf

    documents_dir = tmp_path / "documents"
    nested_dir = documents_dir / "nested"
    nested_dir.mkdir(parents=True)

    pdf_paths = [
        documents_dir / "zebra.pdf",
        nested_dir / "alpha.pdf",
    ]

    for path in pdf_paths:
        pdf = pymupdf.open()
        pdf.new_page()
        pdf.save(path)
        pdf.close()

    from multilingual_rag.ingestion.manifest import (
        compute_sha256,
        generate_document_id,
    )

    matched_id = generate_document_id(
        compute_sha256(pdf_paths[1])
    )

    sources_path = tmp_path / "sources.json"
    sources_path.write_text(
        json.dumps({
            matched_id: {
                "source_origin": "Test source",
                "license": "Test license",
            }
        }),
        encoding="utf-8",
    )

    results = pipeline.list_document_provenance(
        documents_dir,
        sources_path,
    )

    assert [item["path"] for item in results] == [
        "nested/alpha.pdf",
        "zebra.pdf",
    ]

    assert results[0]["document_id"] == matched_id
    assert results[0]["provenance_status"] == "matched"
    assert results[1]["provenance_status"] == "missing"

def test_pipeline_cli_help(capsys, monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        ["pipeline", "--help"],
    )

    with pytest.raises(SystemExit) as error:
        pipeline.main()

    assert error.value.code == 0

    output = capsys.readouterr().out
    assert "--list-provenance" in output
    assert "--local-files-only" in output
    assert "--overwrite" in output


def test_pipeline_cli_lists_provenance_without_loading_tokenizer(
    capsys,
    monkeypatch,
):
    import sys

    from multilingual_rag.ingestion.manifest import PROJECT_ROOT

    monkeypatch.setattr(
        sys,
        "argv",
        ["pipeline", "--list-provenance"],
    )

    results = [
        {
            "document_id": "doc_" + "a" * 64,
            "path": "sample.pdf",
            "provenance_status": "missing",
        }
    ]

    monkeypatch.setattr(
        pipeline,
        "list_document_provenance",
        lambda documents_dir, sources_path: results,
    )

    pipeline.main()

    output = capsys.readouterr().out

    assert "MISSING" in output
    assert "sample.pdf" in output
    assert "Missing provenance: 1" in output