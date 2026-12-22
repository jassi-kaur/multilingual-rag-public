from pathlib import Path

from multilingual_rag.ingestion.manifest import (
    compute_sha256,
    generate_document_id,
)


def resolve_document_identity(
    pdf_path: str | Path,
    manifest_records: list[dict],
) -> dict:
    """Verify a PDF's content identity against corpus manifest records."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file does not exist: {pdf_path}"
        )

    if not isinstance(manifest_records, list):
        raise ValueError("manifest_records must be a list")

    for index, record in enumerate(manifest_records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Manifest record at index {index} must be a dictionary"
            )

    computed_sha256 = compute_sha256(pdf_path)
    expected_document_id = generate_document_id(computed_sha256)

    matching_records = [
        record
        for record in manifest_records
        if (
            record.get("sha256") == computed_sha256
            or record.get("document_id") == expected_document_id
        )
    ]

    if not matching_records:
        raise ValueError(
            f"PDF is not present in the corpus manifest: {pdf_path.name}"
        )

    if len(matching_records) > 1:
        raise ValueError(
            f"Ambiguous manifest identity for PDF: {pdf_path.name}"
        )

    record = matching_records[0]

    if record.get("sha256") != computed_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch for PDF: {pdf_path.name}"
        )

    if record.get("document_id") != expected_document_id:
        raise ValueError(
            f"Manifest document_id mismatch for PDF: {pdf_path.name}"
        )

    return record
