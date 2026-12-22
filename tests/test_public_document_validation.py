
import hashlib

import pytest

from multilingual_rag.embeddings.encode_public_corpus import (
    validate_public_documents,
)
from multilingual_rag.ingestion.metadata_schema import (
    ChunkingConfig,
    DocumentMetadata,
    ExtractionConfig,
    ProvenanceMetadata,
)


def _make_document_metadata(
    sha256: str,
    chunk_count: int = 1,
) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=f"doc_{sha256}",
        source="synthetic-test",
        sha256=sha256,
        page_count=1,
        document_metadata={},
        provenance=ProvenanceMetadata(),
        extraction_config=ExtractionConfig(
            sort=True,
            pymupdf_version="test",
            mupdf_version="test",
            cleaning_pipeline_version="test",
            cleaning_policy_version="test",
        ),
        chunking_config=ChunkingConfig(
            chunker_version="test",
            tokenizer_name="test",
            max_tokens=450,
            overlap_tokens=50,
            prefix="passage: ",
            snap_to_whitespace=True,
        ),
        chunk_count=chunk_count,
        pages_with_chunks=1,
        empty_pages=0,
    )


def _make_allowlist_entry(document_id):
    return {
        "document_id": document_id,
        "source": "Synthetic test source",
        "licence": "CC BY 4.0",
        "licence_url": "https://example.org/licence",
        "title": "Synthetic test document",
        "origin": "Synthetic test fixture",
    }


def _make_manifest_record(document_id, sha256, path="source.pdf"):
    return {
        "document_id": document_id,
        "sha256": sha256,
        "path": path,
    }


def test_accepts_matching_document_with_missing_local_pdf(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    metadata = _make_document_metadata(sha256)

    result = validate_public_documents(
        [_make_allowlist_entry(document_id)],
        [metadata],
        [_make_manifest_record(document_id, sha256)],
    )

    assert result == {document_id: metadata}


def test_rejects_allowlisted_document_missing_from_metadata(
    tmp_path,
    monkeypatch,
):
    document_id = "doc_" + "a" * 64

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(ValueError, match="missing from validated corpus"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [],
            [_make_manifest_record(document_id, "a" * 64)],
        )


def test_rejects_allowlisted_document_missing_from_manifest(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    metadata = _make_document_metadata(sha256)

    with pytest.raises(ValueError, match="missing from validated corpus"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [],
        )


def test_rejects_duplicate_document_metadata_ids(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"
    metadata = _make_document_metadata(sha256)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(ValueError, match="duplicate IDs"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata, metadata],
            [_make_manifest_record(document_id, sha256)],
        )


def test_rejects_duplicate_manifest_ids(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"
    metadata = _make_document_metadata(sha256)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    record = _make_manifest_record(document_id, sha256)

    with pytest.raises(ValueError, match="duplicate IDs"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [record, record],
        )


def test_rejects_document_hash_mismatch(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"
    metadata = _make_document_metadata(sha256)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(ValueError, match="identity does not match"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [_make_manifest_record(document_id, "b" * 64)],
        )


@pytest.mark.parametrize(
    "invalid_path",
    [
        "../outside.pdf",
        "nested/../../outside.pdf",
    ],
)
def test_rejects_pdf_path_escaping_project_root(
    tmp_path,
    monkeypatch,
    invalid_path,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"
    metadata = _make_document_metadata(sha256)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(ValueError, match="escapes project root"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [_make_manifest_record(document_id, sha256, invalid_path)],
        )


def test_rejects_absolute_pdf_path(
    tmp_path,
    monkeypatch,
):
    sha256 = "a" * 64
    document_id = f"doc_{sha256}"
    metadata = _make_document_metadata(sha256)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    absolute_path = str(tmp_path / "source.pdf")

    with pytest.raises(ValueError, match="project-relative"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [_make_manifest_record(document_id, sha256, absolute_path)],
        )


def test_rejects_non_list_corpus_manifest():
    with pytest.raises(ValueError, match="must be a list"):
        validate_public_documents([], [], {})


def test_rejects_invalid_manifest_record():
    with pytest.raises(ValueError, match="invalid record"):
        validate_public_documents([], [], ["invalid"])


def test_rejects_duplicate_allowlisted_identity_with_invalid_manifest_id():
    with pytest.raises(ValueError, match="invalid identity"):
        validate_public_documents(
            [],
            [],
            [{"document_id": None}],
        )


def test_rechecks_hash_when_local_pdf_exists(
    tmp_path,
    monkeypatch,
):
    content = b"Synthetic PDF identity test"
    actual_hash = hashlib.sha256(content).hexdigest()
    document_id = f"doc_{actual_hash}"

    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(content)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    metadata = _make_document_metadata(actual_hash)

    result = validate_public_documents(
        [_make_allowlist_entry(document_id)],
        [metadata],
        [_make_manifest_record(document_id, actual_hash)],
    )

    assert result == {document_id: metadata}


def test_rejects_local_pdf_with_wrong_hash(
    tmp_path,
    monkeypatch,
):
    content = b"Synthetic PDF identity test"
    actual_hash = hashlib.sha256(content).hexdigest()
    expected_hash = "a" * 64
    document_id = f"doc_{expected_hash}"

    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(content)

    monkeypatch.setattr(
        "multilingual_rag.embeddings.encode_public_corpus.PROJECT_ROOT",
        tmp_path,
    )

    metadata = _make_document_metadata(expected_hash)

    with pytest.raises(ValueError, match="identity verification failed"):
        validate_public_documents(
            [_make_allowlist_entry(document_id)],
            [metadata],
            [_make_manifest_record(document_id, expected_hash)],
        )
