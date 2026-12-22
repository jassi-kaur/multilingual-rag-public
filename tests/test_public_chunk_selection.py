
import json
from types import SimpleNamespace

import pytest

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    PageDiagnostics,
)
from multilingual_rag.embeddings.encode_public_corpus import (
    select_public_chunks,
)


def _make_chunk(
    document_id: str,
    chunk_index: int,
    text: str = "Synthetic test text.",
) -> ChunkMetadata:
    start_char = 0
    end_char = len(text)

    identity = {
        "page_number": 1,
        "chunk_index": chunk_index,
        "start_char": start_char,
        "end_char": end_char,
        "text": text,
    }

    return ChunkMetadata(
        chunk_id=generate_chunk_id(document_id, identity),
        document_id=document_id,
        source="synthetic-test",
        page_number=1,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=end_char,
        text=text,
        token_count=5,
        page_diagnostics=PageDiagnostics(
            classification="TEXT",
            character_count=len(text),
            low_text=True,
            contains_images=False,
            ocr_candidate=False,
            review_recommended=True,
        ),
    )


def _write_raw_chunks(path, chunks):
    lines = []

    for chunk in chunks:
        record = chunk.model_dump(mode="json")
        line = json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        lines.append(line + b"  \n")

    path.write_bytes(b"".join(lines))
    return lines


def test_selects_only_public_chunks_in_original_order_and_preserves_raw_bytes(
    tmp_path,
):
    public_id = "doc_" + "a" * 64
    private_id = "doc_" + "b" * 64

    chunks = [
        _make_chunk(public_id, 0),
        _make_chunk(private_id, 0),
        _make_chunk(public_id, 1),
    ]

    chunks_path = tmp_path / "chunks.jsonl"
    raw_lines = _write_raw_chunks(chunks_path, chunks)

    public_documents = {
        public_id: SimpleNamespace(chunk_count=2)
    }

    selected, selected_lines = select_public_chunks(
        chunks,
        public_documents,
        chunks_path,
    )

    assert [chunk.chunk_id for chunk in selected] == [
        chunks[0].chunk_id,
        chunks[2].chunk_id,
    ]

    assert selected_lines == [raw_lines[0], raw_lines[2]]
    assert private_id not in {
        chunk.document_id for chunk in selected
    }


def test_rejects_missing_chunks_file(tmp_path):
    missing_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        select_public_chunks(
            [],
            {},
            missing_path,
        )


def test_rejects_raw_line_count_mismatch(tmp_path):
    document_id = "doc_" + "a" * 64
    chunks = [_make_chunk(document_id, 0)]

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_bytes(b"")

    with pytest.raises(ValueError, match="do not align"):
        select_public_chunks(
            chunks,
            {document_id: SimpleNamespace(chunk_count=1)},
            chunks_path,
        )


def test_rejects_malformed_public_json_record(tmp_path):
    document_id = "doc_" + "a" * 64
    chunk = _make_chunk(document_id, 0)

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_bytes(b"{invalid json}\n")

    with pytest.raises(ValueError, match="invalid JSON"):
        select_public_chunks(
            [chunk],
            {document_id: SimpleNamespace(chunk_count=1)},
            chunks_path,
        )


def test_rejects_raw_record_that_does_not_match_metadata(tmp_path):
    document_id = "doc_" + "a" * 64
    chunk = _make_chunk(document_id, 0)

    chunks_path = tmp_path / "chunks.jsonl"
    raw_lines = _write_raw_chunks(chunks_path, [chunk])

    altered_record = json.loads(raw_lines[0])
    altered_record["chunk_id"] = "chunk_" + "f" * 64

    chunks_path.write_text(
        json.dumps(altered_record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        select_public_chunks(
            [chunk],
            {document_id: SimpleNamespace(chunk_count=1)},
            chunks_path,
        )


def test_rejects_raw_record_with_matching_ids_but_altered_metadata(
    tmp_path,
):
    document_id = "doc_" + "a" * 64
    chunk = _make_chunk(document_id, 0)

    chunks_path = tmp_path / "chunks.jsonl"
    raw_lines = _write_raw_chunks(chunks_path, [chunk])

    altered_record = json.loads(raw_lines[0])
    altered_record["token_count"] += 1

    chunks_path.write_text(
        json.dumps(altered_record, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        select_public_chunks(
            [chunk],
            {document_id: SimpleNamespace(chunk_count=1)},
            chunks_path,
        )


def test_rejects_empty_public_selection(tmp_path):
    private_id = "doc_" + "b" * 64
    chunk = _make_chunk(private_id, 0)

    chunks_path = tmp_path / "chunks.jsonl"
    _write_raw_chunks(chunks_path, [chunk])

    with pytest.raises(ValueError, match="selected no corpus chunks"):
        select_public_chunks(
            [chunk],
            {"doc_" + "a" * 64: SimpleNamespace(chunk_count=1)},
            chunks_path,
        )


def test_rejects_public_document_chunk_count_mismatch(tmp_path):
    document_id = "doc_" + "a" * 64
    chunk = _make_chunk(document_id, 0)

    chunks_path = tmp_path / "chunks.jsonl"
    _write_raw_chunks(chunks_path, [chunk])

    with pytest.raises(ValueError, match="chunk count"):
        select_public_chunks(
            [chunk],
            {document_id: SimpleNamespace(chunk_count=2)},
            chunks_path,
        )
