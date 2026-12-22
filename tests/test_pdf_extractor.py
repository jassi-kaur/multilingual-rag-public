import pytest
import pymupdf
from pathlib import Path

from multilingual_rag.ingestion.pdf_extractor import (
    extract_page_structure,
    extract_pdf,
)


def create_test_pdf(path):
    """Create a small two-page PDF for testing."""

    document = pymupdf.open()

    page1 = document.new_page()
    page1.insert_text((72, 72), "Page one: PDF extraction test.")

    page2 = document.new_page()
    page2.insert_text((72, 72), "Page two: Raw text extraction.")

    document.set_metadata(
        {
            "title": "PDF Extraction Test",
            "author": "Test Author",
        }
    )

    document.save(path)
    document.close()


def test_extract_pdf_returns_expected_structure(tmp_path):
    pdf_path = tmp_path / "test_document.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result["source"] == "test_document.pdf"
    assert result["file_path"] == str(pdf_path)
    assert result["page_count"] == 2

    assert result["extraction_config"]["sort"] is False
    assert result["extraction_config"]["pymupdf_version"] == pymupdf.version[0]
    assert result["extraction_config"]["mupdf_version"] == pymupdf.version[1]

    assert result["metadata"]["title"] == "PDF Extraction Test"
    assert result["metadata"]["author"] == "Test Author"

    assert len(result["pages"]) == 2

    assert result["pages"][0]["page_number"] == 1
    assert "Page one: PDF extraction test." in result["pages"][0]["text"]

    assert result["pages"][1]["page_number"] == 2
    assert "Page two: Raw text extraction." in result["pages"][1]["text"]

    # Verify structural extraction is integrated for every page.
    for page in result["pages"]:
        assert "structure" in page
        assert "blocks" in page["structure"]
        assert len(page["structure"]["blocks"]) > 0

        text_blocks = [
            block
            for block in page["structure"]["blocks"]
            if block["block_type"] == 0
        ]

        assert len(text_blocks) > 0

        extracted_span_text = [
            span["text"]
            for block in text_blocks
            for line in block["lines"]
            for span in line["spans"]
        ]

        assert any(
            "Page one: PDF extraction test." in text
            or "Page two: Raw text extraction." in text
            for text in extracted_span_text
        )

    # Verify page-level diagnostics are integrated.
    for page in result["pages"]:
        assert page["classification"] == "TEXT"
        assert page["character_count"] > 0
        assert page["low_text"] is True
        assert page["contains_images"] is False
        assert page["ocr_candidate"] is False
        assert page["review_recommended"] is True


def test_extract_pdf_records_sort_true(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sorted_document.pdf"
    create_test_pdf(pdf_path)

    received_sort_values = []
    original_helper = extract_page_structure

    def tracking_helper(page, sort=False):
        received_sort_values.append(sort)
        return original_helper(page, sort=sort)

    monkeypatch.setattr(
        "multilingual_rag.ingestion.pdf_extractor.extract_page_structure",
        tracking_helper,
    )

    result = extract_pdf(pdf_path, sort=True)

    assert result["extraction_config"]["sort"] is True
    assert received_sort_values == [True, True]


def test_extract_pdf_raises_error_for_missing_file(tmp_path):
    missing_pdf = tmp_path / "missing.pdf"

    with pytest.raises(pymupdf.FileNotFoundError):
        extract_pdf(missing_pdf)


def test_extract_pdf_raises_error_for_invalid_pdf(tmp_path):
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("This is not a valid PDF file.")

    with pytest.raises(pymupdf.FileDataError):
        extract_pdf(invalid_pdf)


def test_extract_pdf_raises_error_for_encrypted_pdf(tmp_path):
    encrypted_pdf = tmp_path / "encrypted.pdf"

    document = pymupdf.open()
    document.new_page()

    document.save(
        encrypted_pdf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    document.close()

    with pytest.raises(PermissionError):
        extract_pdf(encrypted_pdf)


def test_extract_pdf_raises_error_for_zero_page_pdf(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"

    empty_pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"
        b"endobj\n"
        b"trailer\n"
        b"<< /Root 1 0 R >>\n"
        b"%%EOF"
    )

    with pytest.raises(ValueError, match="zero pages"):
        extract_pdf(empty_pdf)


def test_extract_pdf_raises_error_for_page_extraction_failure(tmp_path, monkeypatch):
    pdf_path = tmp_path / "test_document.pdf"
    create_test_pdf(pdf_path)

    def mock_get_text(*args, **kwargs):
        raise RuntimeError("Simulated page extraction failure")

    monkeypatch.setattr(pymupdf.Page, "get_text", mock_get_text)

    with pytest.raises(RuntimeError, match="page 1"):
        extract_pdf(pdf_path)


def test_extract_pdf_preserves_raw_text_and_adds_cleaned_text(tmp_path, monkeypatch):
    pdf_path = tmp_path / "raw_and_cleaned.pdf"
    create_test_pdf(pdf_path)

    def mock_cleaner(text):
        return {
            "cleaned_text": text + " CLEANED",
            "audit": {"test_audit": True},
        }

    monkeypatch.setattr(
        "multilingual_rag.ingestion.pdf_extractor.clean_text_with_audit",
        mock_cleaner,
    )

    result = extract_pdf(pdf_path)
    page = result["pages"][0]

    assert page["text"].strip() == "Page one: PDF extraction test."
    assert page["cleaned_text"] == page["text"] + " CLEANED"
    assert page["cleaning"] == {"test_audit": True}


def test_extract_pdf_records_cleaning_versions(tmp_path):
    pdf_path = tmp_path / "version_test.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    from multilingual_rag.ingestion.text_cleaner import (
        CLEANING_PIPELINE_VERSION,
        CLEANING_POLICY_VERSION,
    )

    assert (
        result["extraction_config"]["cleaning_pipeline_version"]
        == CLEANING_PIPELINE_VERSION
    )
    assert (
        result["extraction_config"]["cleaning_policy_version"]
        == CLEANING_POLICY_VERSION
    )

    for page in result["pages"]:
        assert page["cleaning"]["pipeline_version"] == CLEANING_PIPELINE_VERSION
        assert page["cleaning"]["policy_version"] == CLEANING_POLICY_VERSION


def test_extract_pdf_preserves_page_mapping_and_page_audits(tmp_path):
    pdf_path = tmp_path / "page_mapping.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result["page_count"] == 2
    assert [page["page_number"] for page in result["pages"]] == [1, 2]

    for page in result["pages"]:
        assert page["cleaned_text"] == page["text"]
        assert isinstance(page["cleaning"], dict)
        assert "rules" in page["cleaning"]


def test_extract_pdf_cleaning_does_not_change_page_diagnostics(tmp_path, monkeypatch):
    pdf_path = tmp_path / "diagnostics_preserved.pdf"
    create_test_pdf(pdf_path)

    def mock_cleaner(text):
        return {
            "cleaned_text": "",
            "audit": {"test_audit": True},
        }

    monkeypatch.setattr(
        "multilingual_rag.ingestion.pdf_extractor.clean_text_with_audit",
        mock_cleaner,
    )

    result = extract_pdf(pdf_path)

    for page in result["pages"]:
        assert page["cleaned_text"] == ""
        assert page["classification"] == "TEXT"
        assert page["character_count"] > 0
        assert page["low_text"] is True
        assert page["contains_images"] is False
        assert page["ocr_candidate"] is False
        assert page["review_recommended"] is True


def test_extract_page_structure_preserves_block_line_span_hierarchy():
    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text((72, 72), "First line of text.")
    page.insert_text((72, 90), "Second line of text.")
    page.insert_text((330, 72), "Right column text.")

    try:
        structure = extract_page_structure(page)

        assert list(structure.keys()) == ["blocks"]
        assert len(structure["blocks"]) == 3

        first_block = structure["blocks"][0]

        assert first_block["block_index"] == 0
        assert first_block["block_type"] == 0
        assert isinstance(first_block["bbox"], list)

        assert len(first_block["lines"]) == 1

        first_line = first_block["lines"][0]

        assert first_line["line_index"] == 0
        assert isinstance(first_line["bbox"], list)

        first_span = first_line["spans"][0]

        assert first_span["text"] == "First line of text."
        assert first_span["font"] == "Helvetica"
        assert first_span["size"] == 11.0
        assert first_span["flags"] == 0
        assert first_span["color"] == 0
        assert isinstance(first_span["bbox"], list)

    finally:
        doc.close()


def test_extract_page_structure_preserves_multiple_spans():
    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text(
        (72, 72),
        "Normal text",
        fontname="helv",
        fontsize=11,
    )
    page.insert_text(
        (150, 72),
        "Bold text",
        fontname="hebo",
        fontsize=11,
    )

    try:
        structure = extract_page_structure(page)
        blocks = structure["blocks"]

        spans = [
            span
            for block in blocks
            if "lines" in block
            for line in block["lines"]
            for span in line["spans"]
        ]

        extracted_text = [span["text"] for span in spans]

        assert "Normal text" in extracted_text
        assert "Bold text" in extracted_text
        assert any(span["font"] == "Helvetica" for span in spans)
        assert any("Bold" in span["font"] for span in spans)

    finally:
        doc.close()


def test_extract_page_structure_preserves_non_text_blocks():
    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text((72, 72), "Text before image.")

    image_doc = pymupdf.open()
    image_page = image_doc.new_page(width=100, height=100)
    image_page.draw_rect((10, 10, 90, 90), color=(1, 0, 0))
    image_bytes = image_doc.convert_to_pdf()
    image_doc.close()

    image_pdf = pymupdf.open(stream=image_bytes, filetype="pdf")
    pixmap = image_pdf[0].get_pixmap()
    image_bytes = pixmap.tobytes("png")
    image_pdf.close()

    page.insert_image(
        pymupdf.Rect(100, 100, 200, 200),
        stream=image_bytes,
    )

    try:
        structure = extract_page_structure(page)

        image_blocks = [
            block
            for block in structure["blocks"]
            if block["block_type"] == 1
        ]

        assert len(image_blocks) == 1
        assert isinstance(image_blocks[0]["bbox"], list)
        assert "lines" not in image_blocks[0]

    finally:
        doc.close()


def test_extract_pdf_raises_error_for_structural_extraction_failure(
    tmp_path, monkeypatch
):
    pdf_path = tmp_path / "structure_failure.pdf"
    create_test_pdf(pdf_path)

    def mock_structure_extraction(page, sort=False):
        raise RuntimeError("Simulated structural extraction failure")

    monkeypatch.setattr(
        "multilingual_rag.ingestion.pdf_extractor.extract_page_structure",
        mock_structure_extraction,
    )

    with pytest.raises(RuntimeError, match="page 1"):
        extract_pdf(pdf_path)


def test_synthetic_scanned_pdf_fixture_properties(synthetic_scanned_pdf):
    """Verify the generated fixture has the required image-only structure."""
    with pymupdf.open(synthetic_scanned_pdf) as document:
        assert len(document) == 3

        for page in document:
            assert page.get_text("text").strip() == ""

            images = page.get_image_info()
            assert len(images) == 1
            assert images[0]["bbox"] == pytest.approx(tuple(page.rect))


def test_extract_pdf_preserves_synthetic_scanned_diagnostics(
    synthetic_scanned_pdf,
):
    result = extract_pdf(synthetic_scanned_pdf)

    assert result["page_count"] == 3
    assert len(result["pages"]) == 3

    for page_number, page in enumerate(result["pages"], start=1):
        assert page["page_number"] == page_number
        assert page["classification"] == "IMAGE-ONLY"
        assert page["character_count"] == 0
        assert page["contains_images"] is True
        assert page["ocr_candidate"] is True
        assert page["review_recommended"] is True
