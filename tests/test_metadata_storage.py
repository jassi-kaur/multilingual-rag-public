import json
import pytest
import multilingual_rag.ingestion.metadata_storage as metadata_storage

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    DocumentMetadata,
)
from multilingual_rag.ingestion.metadata_storage import (
    read_chunk_metadata,
    read_document_metadata,
    write_corpus_metadata_jsonl,
    write_metadata_jsonl,
    read_and_validate_corpus_metadata,
)


@pytest.fixture
def storage_document():
    sha256 = "a" * 64

    data = {
        "document_id": f"doc_{sha256}",
        "source": "sample.pdf",
        "sha256": sha256,
        "page_count": 3,
        "document_metadata": {
            "title": "Sample document",
            "subject": None,
            "keywords": None,
            "creation_date": None,
            "modification_date": None,
        },
        "provenance": {
            "source_origin": "Project corpus sample",
            "license": "unknown",
        },
        "extraction_config": {
            "sort": False,
            "pymupdf_version": "2.1",
            "mupdf_version": "1.28.6",
            "cleaning_pipeline_version": "1.0.0",
            "cleaning_policy_version": "0.9",
        },
        "chunking_config": {
            "chunker_version": "0.1",
            "tokenizer_name": "intfloat/multilingual-e5-small",
            "max_tokens": 450,
            "overlap_tokens": 50,
            "prefix": "passage: ",
            "snap_to_whitespace": True,
        },
        "chunk_count": 5,
        "pages_with_chunks": 2,
        "empty_pages": 1,
    }

    return DocumentMetadata.model_validate(data)


@pytest.fixture
def storage_chunks(storage_document):
    chunks = []

    texts = [
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "Hello multilingual RAG",
        "\u0a2a\u0a70\u0a1c\u0a3e\u0a2c\u0a40 \u0a2d\u0a3e\u0a38\u0a3c\u0a3e",
        "Chunk four test",
        "Chunk five test",
    ]

    for index, text in enumerate(texts):
        data = {
            "document_id": storage_document.document_id,
            "source": storage_document.source,
            "page_number": 2,
            "chunk_index": index,
            "start_char": 0,
            "end_char": len(text),
            "text": text,
            "token_count": 8,
            "page_diagnostics": {
                "classification": "TEXT",
                "character_count": 250,
                "low_text": False,
                "contains_images": False,
                "ocr_candidate": False,
                "review_recommended": False,
            },
        }

        data["chunk_id"] = generate_chunk_id(
            storage_document.document_id,
            data,
        )

        chunks.append(ChunkMetadata.model_validate(data))

    return chunks


@pytest.fixture
def second_storage_enriched(storage_document, storage_chunks):
    sha256 = "b" * 64
    document_id = f"doc_{sha256}"

    second_document = storage_document.model_copy(
        update={
            "document_id": document_id,
            "sha256": sha256,
            "source": "second_sample.pdf",
        }
    )

    second_chunks = []

    for chunk in storage_chunks:
        data = chunk.model_dump()
        data["document_id"] = document_id
        data["source"] = second_document.source
        data["chunk_id"] = generate_chunk_id(document_id, data)

        second_chunks.append(ChunkMetadata.model_validate(data))

    return {
        "document": second_document,
        "chunks": second_chunks,
    }


def test_jsonl_write_and_read_round_trip(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    paths = write_metadata_jsonl(enriched, tmp_path)

    assert paths["documents"].exists()
    assert paths["chunks"].exists()

    chunk_content = paths["chunks"].read_text(encoding="utf-8")

    assert "नमस्ते दुनिया" in chunk_content
    assert "ਪੰਜਾਬੀ ਭਾਸ਼ਾ" in chunk_content

    loaded_documents = read_document_metadata(paths["documents"])
    loaded_chunks = read_chunk_metadata(paths["chunks"])

    assert loaded_documents == [storage_document]
    assert loaded_chunks == storage_chunks


def test_corpus_write_and_read_round_trip(
    tmp_path,
    storage_document,
    storage_chunks,
    second_storage_enriched,
):
    first_enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    paths = write_corpus_metadata_jsonl(
        [first_enriched, second_storage_enriched],
        tmp_path,
    )

    loaded_documents = read_document_metadata(paths["documents"])
    loaded_chunks = read_chunk_metadata(paths["chunks"])

    assert len(loaded_documents) == 2
    assert len(loaded_chunks) == 10

    assert loaded_documents == [
        storage_document,
        second_storage_enriched["document"],
    ]

    assert loaded_chunks == (
        storage_chunks + second_storage_enriched["chunks"]
    )

    document_ids = {document.document_id for document in loaded_documents}

    assert document_ids == {
        storage_document.document_id,
        second_storage_enriched["document"].document_id,
    }

    assert all(chunk.document_id in document_ids for chunk in loaded_chunks)


def test_corpus_writer_rejects_duplicate_document_ids(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    with pytest.raises(ValueError, match="duplicate document_id"):
        write_corpus_metadata_jsonl(
            [enriched, enriched],
            tmp_path,
        )

    assert list(tmp_path.iterdir()) == []



def test_corpus_writer_rejects_duplicate_chunk_ids(
    tmp_path,
    storage_document,
    storage_chunks,
    second_storage_enriched,
):
    duplicate_chunks = []

    for chunk in second_storage_enriched["chunks"]:
        data = chunk.model_dump()
        data["chunk_id"] = storage_chunks[0].chunk_id
        duplicate_chunks.append(ChunkMetadata.model_construct(**data))

    second_enriched = {
        "document": second_storage_enriched["document"],
        "chunks": duplicate_chunks,
    }

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        write_corpus_metadata_jsonl(
            [
                {
                    "document": storage_document,
                    "chunks": storage_chunks,
                },
                second_enriched,
            ],
            tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_corpus_writer_rejects_empty_input(tmp_path):
    with pytest.raises(ValueError, match="non-empty list"):
        write_corpus_metadata_jsonl([], tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_write_refuses_to_overwrite_existing_files(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    paths = write_metadata_jsonl(enriched, tmp_path)

    original_documents = paths["documents"].read_bytes()
    original_chunks = paths["chunks"].read_bytes()

    with pytest.raises(FileExistsError):
        write_metadata_jsonl(enriched, tmp_path)

    assert paths["documents"].read_bytes() == original_documents
    assert paths["chunks"].read_bytes() == original_chunks


def test_write_rejects_inconsistent_chunk_count(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks[:-1],
    }

    with pytest.raises(ValueError, match="chunk_count"):
        write_metadata_jsonl(enriched, tmp_path)

    assert not (tmp_path / "documents.jsonl").exists()
    assert not (tmp_path / "chunks.jsonl").exists()


def test_read_rejects_blank_jsonl_record(
    tmp_path,
    storage_document,
):
    path = tmp_path / "documents.jsonl"

    path.write_text(
        storage_document.model_dump_json() + "\n\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        read_document_metadata(path)


def test_read_rejects_invalid_json(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        read_chunk_metadata(path)


def test_write_allows_overwrite_when_explicitly_enabled(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    first_paths = write_metadata_jsonl(enriched, tmp_path)
    original_documents = first_paths["documents"].read_bytes()

    updated_paths = write_metadata_jsonl(
        enriched,
        tmp_path,
        overwrite=True,
    )

    assert updated_paths == first_paths
    assert updated_paths["documents"].exists()
    assert updated_paths["chunks"].exists()
    assert updated_paths["documents"].read_bytes() == original_documents


def test_write_rejects_non_boolean_overwrite(
    tmp_path,
    storage_document,
    storage_chunks,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        write_metadata_jsonl(
            enriched,
            tmp_path,
            overwrite="false",
        )

    assert list(tmp_path.iterdir()) == []


def test_write_rejects_invalid_document_type(tmp_path):
    enriched = {
        "document": {"document_id": "invalid"},
        "chunks": [],
    }

    with pytest.raises(ValueError, match="document must be DocumentMetadata"):
        write_metadata_jsonl(enriched, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_write_rejects_chunks_from_another_document(
    tmp_path,
    storage_document,
    storage_chunks,
):
    wrong_document_id = f"doc_{'b' * 64}"

    invalid_chunks = []

    for chunk in storage_chunks:
        data = chunk.model_dump()
        data["document_id"] = wrong_document_id
        data["chunk_id"] = generate_chunk_id(
            wrong_document_id,
            data,
        )
        invalid_chunks.append(ChunkMetadata.model_validate(data))

    enriched = {
        "document": storage_document,
        "chunks": invalid_chunks,
    }

    with pytest.raises(ValueError, match="all chunks must belong"):
        write_metadata_jsonl(enriched, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_write_cleans_first_temporary_file_when_second_write_fails(
    tmp_path,
    storage_document,
    storage_chunks,
    monkeypatch,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    original_writer = metadata_storage._write_temporary_jsonl
    call_count = 0

    def failing_second_write(records, path):
        nonlocal call_count
        call_count += 1

        if call_count == 2:
            raise OSError("Simulated second temporary-file failure")

        return original_writer(records, path)

    monkeypatch.setattr(
        metadata_storage,
        "_write_temporary_jsonl",
        failing_second_write,
    )

    with pytest.raises(
        OSError,
        match="Simulated second temporary-file failure",
    ):
        write_metadata_jsonl(enriched, tmp_path)

    assert call_count == 2
    assert list(tmp_path.iterdir()) == []


def test_write_cleans_temporary_file_when_second_replace_fails(
    tmp_path,
    storage_document,
    storage_chunks,
    monkeypatch,
):
    enriched = {
        "document": storage_document,
        "chunks": storage_chunks,
    }

    original_replace = metadata_storage.os.replace
    call_count = 0

    def failing_second_replace(source, destination):
        nonlocal call_count
        call_count += 1

        if call_count == 2:
            raise OSError("Simulated second replacement failure")

        return original_replace(source, destination)

    monkeypatch.setattr(
        metadata_storage.os,
        "replace",
        failing_second_replace,
    )

    with pytest.raises(
        OSError,
        match="Simulated second replacement failure",
    ):
        write_metadata_jsonl(enriched, tmp_path)

    assert call_count == 2
    assert (tmp_path / "documents.jsonl").exists()
    assert not (tmp_path / "chunks.jsonl").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "documents.jsonl"
    ]

def test_read_rejects_schema_invalid_json(tmp_path):
    path = tmp_path / "chunks.jsonl"

    path.write_text(
        '{"chunk_id": "invalid", "text": ""}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        read_chunk_metadata(path)

def test_combined_reader_validates_corpus_metadata(
    tmp_path,
    storage_document,
    storage_chunks,
):
    document = storage_document.model_copy(
        update={
            "pages_with_chunks": 1,
            "empty_pages": 2,
        }
    )

    paths = write_corpus_metadata_jsonl(
        [{"document": document, "chunks": storage_chunks}],
        tmp_path,
    )

    manifest = [{
        "document_id": document.document_id,
        "filename": document.source,
        "sha256": document.sha256,
        "page_count": document.page_count,
    }]

    manifest_path = tmp_path / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    result = read_and_validate_corpus_metadata(
        paths["documents"],
        paths["chunks"],
        manifest_path,
    )

    assert result["documents"] == [document]
    assert result["chunks"] == storage_chunks
    assert result["manifest"] == manifest


def test_combined_reader_rejects_manifest_mismatch(
    tmp_path,
    storage_document,
    storage_chunks,
):
    document = storage_document.model_copy(
        update={
            "pages_with_chunks": 1,
            "empty_pages": 2,
        }
    )

    paths = write_corpus_metadata_jsonl(
        [{"document": document, "chunks": storage_chunks}],
        tmp_path,
    )

    manifest = [{
        "document_id": document.document_id,
        "filename": "wrong_filename.pdf",
        "sha256": document.sha256,
        "page_count": document.page_count,
    }]

    manifest_path = tmp_path / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="source does not match"):
        read_and_validate_corpus_metadata(
            paths["documents"],
            paths["chunks"],
            manifest_path,
        )


def test_combined_reader_rejects_non_array_manifest(
    tmp_path,
    storage_document,
    storage_chunks,
):
    paths = write_corpus_metadata_jsonl(
        [{
            "document": storage_document,
            "chunks": storage_chunks,
        }],
        tmp_path,
    )

    manifest_path = tmp_path / "corpus_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON array"):
        read_and_validate_corpus_metadata(
            paths["documents"],
            paths["chunks"],
            manifest_path,
        )