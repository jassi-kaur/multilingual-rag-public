import pytest

from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.chunk_page import chunk_page
from multilingual_rag.ingestion.chunk_pdf import chunk_pdf
from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
from multilingual_rag.ingestion import chunk_pdf as chunk_pdf_module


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


def make_adapter():
    return TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )


def make_extracted_document():
    return {
        "source": "sample.pdf",
        "file_path": "documents/sample.pdf",
        "page_count": 3,
        "metadata": {"title": "Sample"},
        "extraction_config": {"sort": False},
        "pages": [
            {
                "page_number": 1,
                "cleaned_text": "First page text.",
            },
            {
                "page_number": 2,
                "cleaned_text": "   \n\t ",
            },
            {
                "page_number": 3,
                "cleaned_text": "Third page text.",
            },
        ],
    }


def test_chunk_pdf_calls_extractor_once_with_sort_option(monkeypatch):
    calls = []

    def fake_extract_pdf(path, sort=False):
        calls.append((path, sort))
        return make_extracted_document()

    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        fake_extract_pdf,
    )

    chunk_pdf("documents/sample.pdf", make_adapter(), sort=True)

    assert calls == [("documents/sample.pdf", True)]


def test_chunk_pdf_processes_each_page_independently(monkeypatch):
    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        lambda path, sort=False: make_extracted_document(),
    )

    result = chunk_pdf("documents/sample.pdf", make_adapter())

    assert [chunk["page_number"] for chunk in result["chunks"]] == [1, 3]
    assert [chunk["chunk_index"] for chunk in result["chunks"]] == [0, 0]


def test_chunk_pdf_uses_existing_page_chunker(monkeypatch):
    calls = []

    def fake_chunk_page(page, source, tokenizer_adapter):
        calls.append((page["page_number"], source))
        return []

    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        lambda path, sort=False: make_extracted_document(),
    )
    monkeypatch.setattr(
        chunk_pdf_module,
        "chunk_page",
        fake_chunk_page,
    )

    chunk_pdf("documents/sample.pdf", make_adapter())

    assert calls == [
        (1, "sample.pdf"),
        (2, "sample.pdf"),
        (3, "sample.pdf"),
    ]


def test_chunk_pdf_returns_document_and_chunking_metadata(monkeypatch):
    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        lambda path, sort=False: make_extracted_document(),
    )

    result = chunk_pdf("documents/sample.pdf", make_adapter())

    assert result["source"] == "sample.pdf"
    assert result["file_path"] == "documents/sample.pdf"
    assert result["page_count"] == 3
    assert result["metadata"] == {"title": "Sample"}
    assert result["extraction_config"] == {"sort": False}

    assert result["chunking_config"] == {
        "chunker_version": "0.1",
        "tokenizer_name": "intfloat/multilingual-e5-small",
        "max_tokens": 20,
        "overlap_tokens": 2,
        "prefix": "passage: ",
        "snap_to_whitespace": True,
    }


def test_chunk_pdf_reports_aggregate_counts(monkeypatch):
    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        lambda path, sort=False: make_extracted_document(),
    )

    result = chunk_pdf("documents/sample.pdf", make_adapter())

    assert result["chunk_count"] == len(result["chunks"])
    assert result["pages_with_chunks"] == 2
    assert result["empty_pages"] == 1


def test_chunk_pdf_preserves_page_chunk_provenance(monkeypatch):
    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        lambda path, sort=False: make_extracted_document(),
    )

    result = chunk_pdf("documents/sample.pdf", make_adapter())

    for chunk in result["chunks"]:
        assert chunk["source"] == "sample.pdf"
        assert chunk["page_number"] in (1, 3)
        assert chunk["start_char"] >= 0
        assert chunk["end_char"] > chunk["start_char"]
        assert chunk["text"]
        assert chunk["token_count"] <= 20


def test_chunk_pdf_rejects_invalid_adapter():
    with pytest.raises(ValueError, match="tokenizer_adapter"):
        chunk_pdf("documents/sample.pdf", None)


def test_chunk_pdf_rejects_invalid_sort_option():
    with pytest.raises(ValueError, match="sort"):
        chunk_pdf("documents/sample.pdf", make_adapter(), sort="yes")


def test_chunk_pdf_propagates_extraction_errors(monkeypatch):
    def fake_extract_pdf(path, sort=False):
        raise RuntimeError("Extraction failed")

    monkeypatch.setattr(
        chunk_pdf_module,
        "extract_pdf",
        fake_extract_pdf,
    )

    with pytest.raises(RuntimeError, match="Extraction failed"):
        chunk_pdf("documents/sample.pdf", make_adapter())
