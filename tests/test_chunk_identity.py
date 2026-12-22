import pytest

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id


@pytest.fixture
def sample_chunk():
    return {
        "source": "original.pdf",
        "page_number": 2,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 25,
        "text": "Synthetic chunk text here",
        "token_count": 8,
    }


def test_generates_deterministic_chunk_id(sample_chunk):
    first = generate_chunk_id("doc_abc123", sample_chunk)
    second = generate_chunk_id("doc_abc123", sample_chunk)

    assert first == second
    assert first.startswith("chunk_")
    assert len(first) == 70


def test_filename_does_not_affect_chunk_id(sample_chunk):
    first = generate_chunk_id("doc_abc123", sample_chunk)

    renamed_chunk = sample_chunk.copy()
    renamed_chunk["source"] = "renamed.pdf"

    second = generate_chunk_id("doc_abc123", renamed_chunk)

    assert first == second


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_number", 3),
        ("chunk_index", 1),
        ("start_char", 1),
        ("end_char", 26),
        ("text", "Changed chunk text here"),
    ],
)
def test_chunk_identity_changes_when_identity_field_changes(
    sample_chunk,
    field,
    value,
):
    original = generate_chunk_id("doc_abc123", sample_chunk)

    changed_chunk = sample_chunk.copy()
    changed_chunk[field] = value

    changed = generate_chunk_id("doc_abc123", changed_chunk)

    assert original != changed


def test_document_identity_changes_chunk_id(sample_chunk):
    first = generate_chunk_id("doc_abc123", sample_chunk)
    second = generate_chunk_id("doc_different", sample_chunk)

    assert first != second


@pytest.mark.parametrize(
    "document_id",
    ["", "   ", None, 123],
)
def test_rejects_invalid_document_id(sample_chunk, document_id):
    with pytest.raises(ValueError, match="document_id"):
        generate_chunk_id(document_id, sample_chunk)


def test_rejects_non_dictionary_chunk():
    with pytest.raises(ValueError, match="dictionary"):
        generate_chunk_id("doc_abc123", "invalid")


@pytest.mark.parametrize(
    "field",
    [
        "page_number",
        "chunk_index",
        "start_char",
        "end_char",
        "text",
    ],
)
def test_rejects_missing_required_field(sample_chunk, field):
    invalid_chunk = sample_chunk.copy()
    del invalid_chunk[field]

    with pytest.raises(ValueError, match="missing required fields"):
        generate_chunk_id("doc_abc123", invalid_chunk)


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_number", 0),
        ("page_number", -1),
        ("page_number", True),
        ("chunk_index", -1),
        ("chunk_index", True),
        ("start_char", -1),
        ("start_char", True),
        ("end_char", -1),
        ("end_char", True),
        ("end_char", 0),
        ("start_char", 25),
        ("text", ""),
        ("text", None),
        ("text", 123),
    ],
)
def test_rejects_invalid_chunk_values(sample_chunk, field, value):
    invalid_chunk = sample_chunk.copy()
    invalid_chunk[field] = value

    with pytest.raises(ValueError):
        generate_chunk_id("doc_abc123", invalid_chunk)
