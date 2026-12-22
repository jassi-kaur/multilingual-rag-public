import pytest
from pydantic import ValidationError

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id

from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    DocumentMetadata,
    METADATA_SCHEMA_VERSION,
)


@pytest.fixture
def valid_document():
    sha256 = "a" * 64

    return {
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


@pytest.fixture
def valid_chunk():
    chunk = {
        "document_id": f"doc_{'a' * 64}",
        "source": "sample.pdf",
        "page_number": 2,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 25,
        "text": "Synthetic chunk text here",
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

    chunk["chunk_id"] = generate_chunk_id(
        chunk["document_id"],
        chunk,
    )

    return chunk


def test_valid_document_metadata(valid_document):
    result = DocumentMetadata.model_validate(valid_document)

    assert result.metadata_schema_version == METADATA_SCHEMA_VERSION
    assert result.document_id == valid_document["document_id"]
    assert result.page_count == 3
    assert result.provenance.license == "unknown"


def test_valid_chunk_metadata(valid_chunk):
    result = ChunkMetadata.model_validate(valid_chunk)

    assert result.metadata_schema_version == METADATA_SCHEMA_VERSION
    assert result.chunk_id == valid_chunk["chunk_id"]
    assert result.page_diagnostics.classification == "TEXT"


def test_document_id_must_match_sha256(valid_document):
    valid_document["document_id"] = f"doc_{'c' * 64}"

    with pytest.raises(ValidationError, match="document_id must match"):
        DocumentMetadata.model_validate(valid_document)


def test_document_page_counts_must_equal_page_count(valid_document):
    valid_document["empty_pages"] = 0

    with pytest.raises(ValidationError, match="must equal page_count"):
        DocumentMetadata.model_validate(valid_document)


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_count", 0),
        ("page_count", -1),
        ("chunk_count", -1),
        ("pages_with_chunks", -1),
        ("empty_pages", -1),
        ("sha256", "invalid"),
        ("document_id", "invalid"),
        ("source", ""),
    ],
)
def test_rejects_invalid_document_fields(valid_document, field, value):
    valid_document[field] = value

    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(valid_document)


def test_rejects_unknown_document_field(valid_document):
    valid_document["unexpected"] = "value"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DocumentMetadata.model_validate(valid_document)


def test_rejects_string_instead_of_boolean(valid_document):
    valid_document["extraction_config"]["sort"] = "false"

    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(valid_document)


def test_rejects_invalid_chunk_id(valid_chunk):
    valid_chunk["chunk_id"] = "chunk_invalid"

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


def test_rejects_invalid_chunk_document_id(valid_chunk):
    valid_chunk["document_id"] = "doc_invalid"

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_number", 0),
        ("page_number", -1),
        ("chunk_index", -1),
        ("start_char", -1),
        ("end_char", 0),
        ("start_char", 25),
        ("token_count", 0),
        ("token_count", -1),
        ("text", ""),
        ("source", ""),
    ],
)
def test_rejects_invalid_chunk_fields(valid_chunk, field, value):
    valid_chunk[field] = value

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


def test_rejects_boolean_as_chunk_page_number(valid_chunk):
    valid_chunk["page_number"] = True

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


def test_rejects_unknown_chunk_field(valid_chunk):
    valid_chunk["unexpected"] = "value"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChunkMetadata.model_validate(valid_chunk)


def test_rejects_invalid_page_diagnostic_classification(valid_chunk):
    valid_chunk["page_diagnostics"]["classification"] = "UNKNOWN"

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


def test_rejects_negative_diagnostic_character_count(valid_chunk):
    valid_chunk["page_diagnostics"]["character_count"] = -1

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)


def test_metadata_models_are_immutable(valid_chunk):
    result = ChunkMetadata.model_validate(valid_chunk)

    with pytest.raises(ValidationError):
        result.page_number = 3

def test_chunk_character_offset_length_must_match_text(valid_chunk):
    valid_chunk["end_char"] = 24

    with pytest.raises(ValidationError, match="offset length"):
        ChunkMetadata.model_validate(valid_chunk)

def test_chunk_id_must_match_chunk_identity_fields(valid_chunk):
    valid_chunk["chunk_index"] = 1

    with pytest.raises(ValidationError, match="chunk_id does not match"):
        ChunkMetadata.model_validate(valid_chunk)

@pytest.mark.parametrize(
    "classification,character_count,contains_images",
    [
        ("TEXT", 0, False),
        ("TEXT", 0, True),
        ("IMAGE-ONLY", 10, True),
        ("IMAGE-ONLY", 0, False),
        ("BLANK", 10, False),
        ("BLANK", 0, True),
    ],
)
def test_rejects_inconsistent_page_classification(
    valid_chunk,
    classification,
    character_count,
    contains_images,
):
    valid_chunk["page_diagnostics"].update(
        {
            "classification": classification,
            "character_count": character_count,
            "contains_images": contains_images,
        }
    )

    with pytest.raises(ValidationError):
        ChunkMetadata.model_validate(valid_chunk)

def test_ocr_candidate_must_match_page_evidence(valid_chunk):
    valid_chunk["page_diagnostics"]["ocr_candidate"] = True

    with pytest.raises(ValidationError, match="ocr_candidate"):
        ChunkMetadata.model_validate(valid_chunk)

def test_review_recommended_must_match_page_evidence(valid_chunk):
    valid_chunk["page_diagnostics"]["review_recommended"] = True

    with pytest.raises(ValidationError, match="review_recommended"):
        ChunkMetadata.model_validate(valid_chunk)