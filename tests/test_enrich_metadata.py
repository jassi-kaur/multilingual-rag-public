import pymupdf

import multilingual_rag.ingestion.enrich_metadata as enrichment
from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
from multilingual_rag.ingestion.manifest import (
    compute_sha256,
    generate_document_id,
)


class FakeFastTokenizer:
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
        tokens = []
        offsets = []

        if text.startswith(prefix):
            text_offset = len(prefix)
            body = text[text_offset:]
        else:
            text_offset = 0
            body = text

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


def create_test_pdf(path):
    document = pymupdf.open()

    page = document.new_page()
    page.insert_text(
        (72, 72),
        "Synthetic document for metadata enrichment testing.",
    )

    document.new_page()

    document.set_metadata(
        {
            "title": "Metadata Enrichment Test",
            "author": "Test Author",
        }
    )

    document.save(path)
    document.close()

    return path


def build_manifest_record(pdf_path):
    sha256 = compute_sha256(pdf_path)

    return {
        "document_id": generate_document_id(sha256),
        "filename": pdf_path.name,
        "sha256": sha256,
        "source_origin": "Synthetic test corpus",
        "license": "Test license",
        "citation": "Synthetic test citation",
    }


def make_tokenizer_adapter():
    return TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(
            max_tokens=20,
            overlap_tokens=2,
        ),
    )


def test_build_enriched_document_integrates_extraction_and_chunking(
    tmp_path,
    monkeypatch,
):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    manifest_record = build_manifest_record(pdf_path)

    original_extract_pdf = enrichment.extract_pdf
    extraction_calls = []

    def tracking_extract_pdf(path, sort=False):
        extraction_calls.append((path, sort))
        return original_extract_pdf(path, sort=sort)

    monkeypatch.setattr(
        enrichment,
        "extract_pdf",
        tracking_extract_pdf,
    )

    result = enrichment.build_enriched_document(
        pdf_path=pdf_path,
        manifest_records=[manifest_record],
        tokenizer_adapter=make_tokenizer_adapter(),
    )

    document = result["document"]
    chunks = result["chunks"]

    assert extraction_calls == [(pdf_path, False)]

    assert document.document_id == manifest_record["document_id"]
    assert document.sha256 == manifest_record["sha256"]
    assert document.source == pdf_path.name
    assert document.page_count == 2

    assert document.chunk_count == len(chunks)
    assert document.chunk_count > 0
    assert document.pages_with_chunks == 1
    assert document.empty_pages == 1

    assert document.provenance.source_origin == "Synthetic test corpus"
    assert document.provenance.license == "Test license"
    assert document.provenance.citation == "Synthetic test citation"

    assert document.extraction_config.sort is False
    assert document.chunking_config.tokenizer_name == (
        "intfloat/multilingual-e5-small"
    )
    assert document.chunking_config.max_tokens == 20
    assert document.chunking_config.overlap_tokens == 2

    for chunk in chunks:
        assert chunk.document_id == document.document_id
        assert chunk.source == pdf_path.name
        assert chunk.page_number == 1
        assert chunk.token_count <= 20
        assert chunk.page_diagnostics.classification == "TEXT"
        assert chunk.page_diagnostics.character_count > 0
        assert chunk.page_diagnostics.low_text is True
        assert chunk.page_diagnostics.contains_images is False
        assert chunk.page_diagnostics.ocr_candidate is False
        assert chunk.page_diagnostics.review_recommended is True

        assert chunk.chunk_id.startswith("chunk_")
        assert len(chunk.chunk_id) == 70


def test_build_enriched_document_rejects_unknown_pdf(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "unknown.pdf")

    import pytest

    with pytest.raises(ValueError, match="not present"):
        enrichment.build_enriched_document(
            pdf_path=pdf_path,
            manifest_records=[],
            tokenizer_adapter=make_tokenizer_adapter(),
        )


def test_build_enriched_document_rejects_invalid_tokenizer_adapter(
    tmp_path,
):
    pdf_path = create_test_pdf(tmp_path / "sample.pdf")
    manifest_record = build_manifest_record(pdf_path)

    import pytest

    with pytest.raises(
        ValueError,
        match="tokenizer_adapter must be a TokenizerAdapter",
    ):
        enrichment.build_enriched_document(
            pdf_path=pdf_path,
            manifest_records=[manifest_record],
            tokenizer_adapter=None,
        )

def test_build_enriched_document_preserves_identity_after_rename(
    tmp_path,
):
    original_path = create_test_pdf(tmp_path / "original.pdf")
    manifest_record = build_manifest_record(original_path)

    original_document_id = manifest_record["document_id"]

    renamed_path = tmp_path / "renamed.pdf"
    original_path.rename(renamed_path)

    result = enrichment.build_enriched_document(
        pdf_path=renamed_path,
        manifest_records=[manifest_record],
        tokenizer_adapter=make_tokenizer_adapter(),
    )

    document = result["document"]
    chunks = result["chunks"]

    assert document.document_id == original_document_id
    assert document.source == "renamed.pdf"

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk.document_id == original_document_id
        assert chunk.source == "renamed.pdf"

def test_build_enriched_document_handles_missing_provenance(tmp_path):
    pdf_path = create_test_pdf(tmp_path / "minimal.pdf")
    sha256 = compute_sha256(pdf_path)

    minimal_record = {
        "document_id": generate_document_id(sha256),
        "filename": pdf_path.name,
        "sha256": sha256,
    }

    result = enrichment.build_enriched_document(
        pdf_path=pdf_path,
        manifest_records=[minimal_record],
        tokenizer_adapter=make_tokenizer_adapter(),
    )

    provenance = result["document"].provenance

    assert provenance.source_origin == "unknown"
    assert provenance.license == "unknown"
    assert provenance.citation is None
    assert provenance.doi is None
    assert provenance.pmcid is None
    assert provenance.source_url is None
    assert provenance.license_url is None
    assert provenance.download_date is None

def test_chunk_diagnostics_match_extracted_page(tmp_path, monkeypatch):
    pdf_path = create_test_pdf(tmp_path / "diagnostics.pdf")
    manifest_record = build_manifest_record(pdf_path)

    extracted = enrichment.extract_pdf(pdf_path)

    expected_pages = {
        page["page_number"]: {
            "classification": page["classification"],
            "character_count": page["character_count"],
            "low_text": page["low_text"],
            "contains_images": page["contains_images"],
            "ocr_candidate": page["ocr_candidate"],
            "review_recommended": page["review_recommended"],
        }
        for page in extracted["pages"]
    }

    result = enrichment.build_enriched_document(
        pdf_path=pdf_path,
        manifest_records=[manifest_record],
        tokenizer_adapter=make_tokenizer_adapter(),
    )

    assert result["chunks"]

    for chunk in result["chunks"]:
        assert chunk.page_diagnostics.model_dump() == (
            expected_pages[chunk.page_number]
        )

def test_build_enriched_document_preserves_sort_configuration(
    tmp_path,
    monkeypatch,
):
    pdf_path = create_test_pdf(tmp_path / "sorted.pdf")
    manifest_record = build_manifest_record(pdf_path)

    original_extract_pdf = enrichment.extract_pdf
    captured = {}

    def tracking_extract_pdf(path, sort=False):
        captured["sort"] = sort
        return original_extract_pdf(path, sort=sort)

    monkeypatch.setattr(
        enrichment,
        "extract_pdf",
        tracking_extract_pdf,
    )

    result = enrichment.build_enriched_document(
        pdf_path=pdf_path,
        manifest_records=[manifest_record],
        tokenizer_adapter=make_tokenizer_adapter(),
        sort=True,
    )

    assert captured["sort"] is True
    assert result["document"].extraction_config.sort is True
