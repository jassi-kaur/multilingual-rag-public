import pytest
import pymupdf

from multilingual_rag.ingestion.document_identity import (
    resolve_document_identity,
)
from multilingual_rag.ingestion.manifest import (
    compute_sha256,
    generate_document_id,
)


def create_test_pdf(path, text="Synthetic test document"):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def build_manifest_record(pdf_path):
    sha256 = compute_sha256(pdf_path)

    return {
        "document_id": generate_document_id(sha256),
        "filename": pdf_path.name,
        "sha256": sha256,
        "status": "catalogued",
    }


def test_resolves_matching_document_identity(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    record = build_manifest_record(pdf_path)

    result = resolve_document_identity(pdf_path, [record])

    assert result is record


def test_resolves_renamed_pdf_by_content_identity(tmp_path):
    original_path = create_test_pdf(tmp_path / "original.pdf")
    record = build_manifest_record(original_path)

    renamed_path = tmp_path / "renamed.pdf"
    original_path.rename(renamed_path)

    result = resolve_document_identity(renamed_path, [record])

    assert result is record


def test_rejects_pdf_missing_from_manifest(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "unknown.pdf")

    with pytest.raises(ValueError, match="not present"):
        resolve_document_identity(pdf_path, [])


def test_rejects_matching_hash_with_wrong_document_id(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    record = build_manifest_record(pdf_path)
    record["document_id"] = "doc_wrong"

    with pytest.raises(ValueError, match="document_id mismatch"):
        resolve_document_identity(pdf_path, [record])


def test_rejects_matching_document_id_with_wrong_hash(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    record = build_manifest_record(pdf_path)
    record["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_document_identity(pdf_path, [record])


def test_rejects_duplicate_matching_records(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    record = build_manifest_record(pdf_path)

    duplicate = record.copy()

    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_document_identity(pdf_path, [record, duplicate])


def test_rejects_missing_pdf_file(tmp_path):
    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        resolve_document_identity(missing_path, [])


@pytest.mark.parametrize(
    "manifest_records",
    [
        None,
        {},
        "invalid",
    ],
)
def test_rejects_invalid_manifest_records_container(
    tmp_path,
    manifest_records,
):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")

    with pytest.raises(ValueError, match="must be a list"):
        resolve_document_identity(pdf_path, manifest_records)


def test_rejects_non_dictionary_manifest_record(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")

    with pytest.raises(ValueError, match="must be a dictionary"):
        resolve_document_identity(pdf_path, ["invalid"])
