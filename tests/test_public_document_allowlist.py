import json
import re
from pathlib import Path


def test_public_document_allowlist_is_valid():
    project_root = Path(__file__).resolve().parents[1]
    allowlist_path = project_root / "datasets" / "evaluation" / "public_document_allowlist.json"

    raw = allowlist_path.read_bytes()
    content = raw.decode("utf-8")
    data = json.loads(content)

    assert data["allowlist_schema_version"] == 1
    assert isinstance(data["documents"], list)
    assert data["documents"], "Allowlist must contain at least one document"

    required_fields = (
        "document_id",
        "source",
        "licence",
        "licence_url",
        "title",
        "origin",
    )
    document_ids = []

    for document in data["documents"]:
        assert isinstance(document, dict)
        for field in required_fields:
            assert field in document, f"Missing required field: {field}"
            value = document[field]
            assert isinstance(value, str) and value.strip(), f"Empty or invalid field: {field}"
            assert "<TO BE" not in value.upper(), f"Placeholder found in field: {field}"

        document_id = document["document_id"]
        assert re.fullmatch(r"doc_[0-9a-f]{64}", document_id)
        document_ids.append(document_id)

    assert len(document_ids) == len(set(document_ids)), "Document IDs must be unique"
