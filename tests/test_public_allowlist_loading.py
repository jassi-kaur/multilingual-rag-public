
import json

import pytest

from multilingual_rag.embeddings.encode_public_corpus import (
    load_public_allowlist,
)


def _valid_entry(document_id=None):
    return {
        "document_id": document_id or "doc_" + "a" * 64,
        "source": "Synthetic test source",
        "licence": "CC BY 4.0",
        "licence_url": "https://example.org/licence",
        "title": "Synthetic test document",
        "origin": "Synthetic test fixture",
    }


def _write_allowlist(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )


def test_loads_valid_allowlist(tmp_path):
    path = tmp_path / "allowlist.json"
    entry = _valid_entry()
    data = {
        "allowlist_schema_version": 1,
        "documents": [entry],
    }
    _write_allowlist(path, data)

    loaded_data, documents = load_public_allowlist(path)

    assert loaded_data == data
    assert documents == [entry]


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"allowlist_schema_version": 2, "documents": [_valid_entry()]},
        {"allowlist_schema_version": 1, "documents": []},
        {"allowlist_schema_version": 1, "documents": "invalid"},
    ],
    ids=[
        "wrong-root-type",
        "wrong-schema-version",
        "empty-documents",
        "wrong-documents-type",
    ],
)
def test_rejects_invalid_allowlist_structure(tmp_path, data):
    path = tmp_path / "allowlist.json"
    _write_allowlist(path, data)

    with pytest.raises(ValueError):
        load_public_allowlist(path)


def test_rejects_non_dictionary_entry(tmp_path):
    path = tmp_path / "allowlist.json"
    _write_allowlist(
        path,
        {
            "allowlist_schema_version": 1,
            "documents": ["invalid"],
        },
    )

    with pytest.raises(ValueError, match="invalid entry"):
        load_public_allowlist(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_id", ""),
        ("document_id", "doc_invalid"),
        ("source", ""),
        ("licence", "   "),
        ("licence_url", None),
        ("title", 123),
        ("origin", "<TO BE COMPLETED>"),
    ],
)
def test_rejects_invalid_required_field(tmp_path, field, value):
    path = tmp_path / "allowlist.json"
    entry = _valid_entry()
    entry[field] = value

    _write_allowlist(
        path,
        {
            "allowlist_schema_version": 1,
            "documents": [entry],
        },
    )

    with pytest.raises(ValueError):
        load_public_allowlist(path)


def test_rejects_duplicate_document_ids(tmp_path):
    path = tmp_path / "allowlist.json"
    first = _valid_entry()
    second = _valid_entry()

    _write_allowlist(
        path,
        {
            "allowlist_schema_version": 1,
            "documents": [first, second],
        },
    )

    with pytest.raises(ValueError, match="duplicate document IDs"):
        load_public_allowlist(path)


def test_rejects_invalid_json(tmp_path):
    path = tmp_path / "allowlist.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        load_public_allowlist(path)


def test_rejects_missing_allowlist_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(ValueError):
        load_public_allowlist(path)
