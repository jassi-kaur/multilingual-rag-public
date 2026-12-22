
import json
from collections import defaultdict
from pathlib import Path

import pytest

from multilingual_rag.ingestion.manifest import compute_sha256
from multilingual_rag.ingestion.metadata_storage import (
    read_chunk_metadata,
    read_document_metadata,
)
from multilingual_rag.ingestion.metadata_validation import (
    validate_corpus_metadata,
)
from multilingual_rag.ingestion.pdf_extractor import extract_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENTS_PATH = PROJECT_ROOT / "datasets" / "processed" / "metadata" / "documents.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "datasets" / "processed" / "metadata" / "chunks.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "corpus_manifest.json"


def _missing_real_corpus_resources(project_root):
    required_paths = [
        project_root / "datasets" / "processed" / "metadata" / "documents.jsonl",
        project_root / "datasets" / "processed" / "metadata" / "chunks.jsonl",
        project_root / "configs" / "corpus_manifest.json",
    ]

    missing = [
        str(path.relative_to(project_root))
        for path in required_paths
        if not path.is_file()
    ]

    manifest_path = project_root / "configs" / "corpus_manifest.json"

    if not manifest_path.is_file():
        return missing

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest_records = json.load(file)

    for record in manifest_records:
        pdf_path = project_root / record["path"]

        if not pdf_path.is_file():
            missing.append(str(pdf_path.relative_to(project_root)))

    return missing


def test_missing_corpus_metadata_is_detected(tmp_path):
    missing = _missing_real_corpus_resources(tmp_path)

    assert "datasets\\processed\\metadata\\documents.jsonl" in missing
    assert "datasets\\processed\\metadata\\chunks.jsonl" in missing
    assert "configs\\corpus_manifest.json" in missing


def test_missing_source_pdf_is_detected(tmp_path):
    metadata_dir = tmp_path / "datasets" / "processed" / "metadata"
    metadata_dir.mkdir(parents=True)

    (metadata_dir / "documents.jsonl").write_text(
        "",
        encoding="utf-8",
    )
    (metadata_dir / "chunks.jsonl").write_text(
        "",
        encoding="utf-8",
    )

    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()

    (configs_dir / "corpus_manifest.json").write_text(
        json.dumps([{"path": "documents/missing.pdf"}]),
        encoding="utf-8",
    )

    missing = _missing_real_corpus_resources(tmp_path)

    assert "documents\\missing.pdf" in missing


def test_real_corpus_chunk_offsets_match_extracted_page_text():
    missing = _missing_real_corpus_resources(PROJECT_ROOT)

    if missing:
        pytest.skip(
            "Real corpus resources are unavailable: " + ", ".join(missing)
        )

    documents = read_document_metadata(DOCUMENTS_PATH)
    chunks = read_chunk_metadata(CHUNKS_PATH)

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest_records = json.load(file)

    validate_corpus_metadata(
        documents=documents,
        chunks=chunks,
        manifest_records=manifest_records,
    )

    assert len(documents) == 5
    assert len(chunks) == 75
    assert len(manifest_records) == 5

    documents_by_id = {
        document.document_id: document
        for document in documents
    }

    manifest_by_id = {
        record["document_id"]: record
        for record in manifest_records
    }

    chunks_by_document_page = defaultdict(list)

    for chunk in chunks:
        chunks_by_document_page[
            (chunk.document_id, chunk.page_number)
        ].append(chunk)


    total_pages = 0
    total_chunks = 0

    for document_id, document in documents_by_id.items():
        manifest_record = manifest_by_id[document_id]

        pdf_path = PROJECT_ROOT / manifest_record["path"]

        assert pdf_path.is_file(), (
            f"Source PDF is missing: {document.source}"
        )

        assert compute_sha256(pdf_path) == document.sha256, (
            f"Source PDF hash mismatch: {document.source}"
        )

        extracted = extract_pdf(
            pdf_path,
            sort=document.extraction_config.sort,
        )

        assert extracted["source"] == document.source
        assert extracted["page_count"] == document.page_count

        pages_by_number = {
            page["page_number"]: page
            for page in extracted["pages"]
        }

        assert len(pages_by_number) == document.page_count

        total_pages += len(pages_by_number)

        for page_number, page in pages_by_number.items():
            page_text = page["cleaned_text"]

            page_chunks = sorted(
                chunks_by_document_page[
                    (document_id, page_number)
                ],
                key=lambda chunk: chunk.chunk_index,
            )

            indices = [
                chunk.chunk_index
                for chunk in page_chunks
            ]

            assert indices == list(range(len(page_chunks))), (
                f"Non-contiguous chunk indices: "
                f"{document.source}, page {page_number}"
            )

            covered = bytearray(len(page_text))

            for chunk in page_chunks:
                assert chunk.source == document.source
                assert chunk.page_number == page_number

                start = chunk.start_char
                end = chunk.end_char

                assert 0 <= start < end <= len(page_text), (
                    f"Invalid offsets: {document.source}, "
                    f"page {page_number}, chunk {chunk.chunk_index}"
                )

                if chunk.text != page_text[start:end]:
                    pytest.fail(
                        f"Source slice mismatch: {document.source}, "
                        f"page {page_number}, chunk {chunk.chunk_index}"
                    )

                covered[start:end] = b"\x01" * (end - start)

            for character_index, character in enumerate(page_text):
                if (
                    not character.isspace()
                    and not covered[character_index]
                ):
                    pytest.fail(
                        f"Uncovered non-whitespace character: "
                        f"{document.source}, page {page_number}, "
                        f"character offset {character_index}"
                    )

            total_chunks += len(page_chunks)

    assert total_pages == 42
    assert total_chunks == 75
