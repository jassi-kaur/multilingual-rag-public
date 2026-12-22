import copy

import pytest

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    ChunkingConfig,
    DocumentMetadata,
    ExtractionConfig,
    PageDiagnostics,
    ProvenanceMetadata,
)
from multilingual_rag.ingestion.metadata_validation import (
    validate_corpus_metadata,
)


def make_document(
    source: str,
    digest_character: str,
    page_count: int,
    chunk_count: int,
    pages_with_chunks: int,
    empty_pages: int,
) -> DocumentMetadata:
    sha256 = digest_character * 64

    return DocumentMetadata(
        document_id=f"doc_{sha256}",
        source=source,
        sha256=sha256,
        page_count=page_count,
        document_metadata={},
        provenance=ProvenanceMetadata(),
        extraction_config=ExtractionConfig(
            sort=False,
            pymupdf_version="test",
            mupdf_version="test",
            cleaning_pipeline_version="1.0.0",
            cleaning_policy_version="0.7",
        ),
        chunking_config=ChunkingConfig(
            chunker_version="1.0.0",
            tokenizer_name="test-tokenizer",
            max_tokens=100,
            overlap_tokens=0,
            prefix="passage: ",
            snap_to_whitespace=True,
        ),
        chunk_count=chunk_count,
        pages_with_chunks=pages_with_chunks,
        empty_pages=empty_pages,
    )


def make_chunk(
    document: DocumentMetadata,
    page_number: int,
    chunk_index: int,
    text: str,
) -> ChunkMetadata:
    identity = {
        "page_number": page_number,
        "chunk_index": chunk_index,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
    }

    return ChunkMetadata(
        chunk_id=generate_chunk_id(document.document_id, identity),
        document_id=document.document_id,
        source=document.source,
        page_number=page_number,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(text),
        text=text,
        token_count=1,
        page_diagnostics=PageDiagnostics(
            classification="TEXT",
            character_count=len(text),
            low_text=False,
            contains_images=False,
            ocr_candidate=False,
            review_recommended=False,
        ),
    )


def make_valid_corpus():
    first_document = make_document(
        source="first.pdf",
        digest_character="a",
        page_count=3,
        chunk_count=3,
        pages_with_chunks=2,
        empty_pages=1,
    )

    scanned_document = make_document(
        source="scanned.pdf",
        digest_character="b",
        page_count=2,
        chunk_count=0,
        pages_with_chunks=0,
        empty_pages=2,
    )

    chunks = [
        make_chunk(first_document, 1, 0, "alpha"),
        make_chunk(first_document, 1, 1, "bravo"),
        make_chunk(first_document, 3, 0, "charlie"),
    ]

    documents = [first_document, scanned_document]

    manifest_records = [
        {
            "document_id": document.document_id,
            "filename": document.source,
            "sha256": document.sha256,
            "page_count": document.page_count,
        }
        for document in documents
    ]

    return documents, chunks, manifest_records


def test_validate_corpus_metadata_accepts_valid_multi_document_corpus():
    documents, chunks, manifest_records = make_valid_corpus()

    assert validate_corpus_metadata(
        documents,
        chunks,
        manifest_records,
    ) is None


def test_validate_corpus_metadata_accepts_documents_without_chunks():
    scanned_document = make_document(
        source="scanned.pdf",
        digest_character="c",
        page_count=3,
        chunk_count=0,
        pages_with_chunks=0,
        empty_pages=3,
    )

    manifest = [{
        "document_id": scanned_document.document_id,
        "filename": scanned_document.source,
        "sha256": scanned_document.sha256,
        "page_count": scanned_document.page_count,
    }]

    assert validate_corpus_metadata(
        [scanned_document],
        [],
        manifest,
    ) is None


def test_validate_corpus_metadata_does_not_mutate_inputs():
    documents, chunks, manifest_records = make_valid_corpus()

    original_documents = [
        document.model_dump(mode="python")
        for document in documents
    ]
    original_chunks = [
        chunk.model_dump(mode="python")
        for chunk in chunks
    ]
    original_manifest = copy.deepcopy(manifest_records)

    validate_corpus_metadata(documents, chunks, manifest_records)

    assert [
        document.model_dump(mode="python")
        for document in documents
    ] == original_documents

    assert [
        chunk.model_dump(mode="python")
        for chunk in chunks
    ] == original_chunks

    assert manifest_records == original_manifest


@pytest.mark.parametrize(
    ("documents", "chunks", "manifest_records", "message"),
    [
        (None, [], [], "documents must be a list"),
        ([], None, [], "chunks must be a list"),
        ([], [], None, "manifest_records must be a list"),
        ([], [], [], "must not be empty"),
    ],
)
def test_validate_corpus_metadata_rejects_invalid_or_empty_inputs(
    documents,
    chunks,
    manifest_records,
    message,
):
    with pytest.raises(ValueError, match=message):
        validate_corpus_metadata(
            documents,
            chunks,
            manifest_records,
        )


def test_validate_corpus_metadata_rejects_wrong_document_type():
    _, chunks, manifest = make_valid_corpus()

    with pytest.raises(ValueError, match="every document"):
        validate_corpus_metadata([{}], chunks, manifest)


def test_validate_corpus_metadata_rejects_wrong_chunk_type():
    documents, _, manifest = make_valid_corpus()

    with pytest.raises(ValueError, match="every chunk"):
        validate_corpus_metadata(documents, [{}], manifest)


def test_validate_corpus_metadata_rejects_wrong_manifest_record_type():
    documents, chunks, _ = make_valid_corpus()

    with pytest.raises(ValueError, match="every manifest record"):
        validate_corpus_metadata(documents, chunks, [None])


def test_validate_corpus_metadata_rejects_duplicate_document_ids():
    documents, chunks, manifest = make_valid_corpus()

    with pytest.raises(ValueError, match="duplicate document_id in metadata"):
        validate_corpus_metadata(
            [documents[0], documents[0]],
            chunks,
            manifest[:1],
        )


def test_validate_corpus_metadata_rejects_duplicate_manifest_ids():
    documents, chunks, manifest = make_valid_corpus()

    with pytest.raises(ValueError, match="duplicate document_id in manifest"):
        validate_corpus_metadata(
            documents[:1],
            chunks,
            [manifest[0], manifest[0]],
        )


def test_validate_corpus_metadata_rejects_document_manifest_id_mismatch():
    documents, chunks, manifest = make_valid_corpus()

    with pytest.raises(ValueError, match="IDs do not match"):
        validate_corpus_metadata(
            documents,
            chunks,
            manifest[:1],
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("document_id", "", "invalid document_id"),
        ("document_id", "first.pdf", "invalid document_id"),
        ("sha256", "invalid", "invalid SHA256"),
        ("sha256", "A" * 64, "invalid SHA256"),
        ("filename", "", "invalid filename"),
        ("filename", "   ", "invalid filename"),
        ("page_count", True, "invalid page_count"),
        ("page_count", 1.0, "invalid page_count"),
        ("page_count", 0, "invalid page_count"),
        ("page_count", -1, "invalid page_count"),
    ],
)
def test_validate_corpus_metadata_rejects_malformed_manifest_fields(
    field,
    value,
    message,
):
    documents, chunks, manifest = make_valid_corpus()
    invalid_manifest = [dict(manifest[0])]
    invalid_manifest[0][field] = value

    with pytest.raises(ValueError, match=message):
        validate_corpus_metadata(
            documents[:1],
            chunks,
            invalid_manifest,
        )


def test_validate_corpus_metadata_rejects_manifest_id_sha_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_manifest = [dict(manifest[0])]
    invalid_manifest[0]["sha256"] = "d" * 64

    with pytest.raises(ValueError, match="does not match SHA256"):
        validate_corpus_metadata(
            documents[:1],
            chunks,
            invalid_manifest,
        )


def test_validate_corpus_metadata_rejects_source_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_document = documents[0].model_copy(
        update={"source": "renamed.pdf"}
    )

    with pytest.raises(ValueError, match="source does not match"):
        validate_corpus_metadata(
            [invalid_document],
            chunks,
            manifest[:1],
        )


def test_validate_corpus_metadata_rejects_sha256_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_document = documents[0].model_copy(
        update={"sha256": "d" * 64}
    )

    with pytest.raises(ValueError, match="SHA256 does not match"):
        validate_corpus_metadata(
            [invalid_document],
            chunks,
            manifest[:1],
        )


def test_validate_corpus_metadata_rejects_page_count_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_manifest = [dict(manifest[0])]
    invalid_manifest[0]["page_count"] = 4

    with pytest.raises(ValueError, match="page_count does not match"):
        validate_corpus_metadata(
            documents[:1],
            chunks,
            invalid_manifest,
        )


def test_validate_corpus_metadata_rejects_duplicate_chunk_ids():
    documents, chunks, manifest = make_valid_corpus()
    duplicated_chunks = [chunks[0], chunks[0], chunks[2]]

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        validate_corpus_metadata(
            documents,
            duplicated_chunks,
            manifest,
        )


def test_validate_corpus_metadata_rejects_unknown_chunk_document():
    documents, chunks, manifest = make_valid_corpus()
    invalid_chunk = chunks[0].model_copy(
        update={"document_id": f"doc_{'d' * 64}"}
    )

    with pytest.raises(ValueError, match="unknown document"):
        validate_corpus_metadata(
            documents,
            [invalid_chunk, *chunks[1:]],
            manifest,
        )


def test_validate_corpus_metadata_rejects_chunk_source_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_chunk = chunks[0].model_copy(
        update={"source": "other.pdf"}
    )

    with pytest.raises(ValueError, match="chunk source does not match"):
        validate_corpus_metadata(
            documents,
            [invalid_chunk, *chunks[1:]],
            manifest,
        )


def test_validate_corpus_metadata_rejects_chunk_page_beyond_document():
    documents, chunks, manifest = make_valid_corpus()
    invalid_chunk = chunks[0].model_copy(
        update={"page_number": 4}
    )

    with pytest.raises(ValueError, match="exceeds document page_count"):
        validate_corpus_metadata(
            documents,
            [invalid_chunk, *chunks[1:]],
            manifest,
        )


def test_validate_corpus_metadata_rejects_chunk_count_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_document = documents[0].model_copy(
        update={"chunk_count": 99}
    )

    with pytest.raises(ValueError, match="chunk_count"):
        validate_corpus_metadata(
            [invalid_document, documents[1]],
            chunks,
            manifest,
        )


def test_validate_corpus_metadata_rejects_pages_with_chunks_mismatch():
    documents, chunks, manifest = make_valid_corpus()
    invalid_document = documents[0].model_copy(
        update={
            "pages_with_chunks": 1,
            "empty_pages": 2,
        }
    )

    with pytest.raises(ValueError, match="pages with chunks"):
        validate_corpus_metadata(
            [invalid_document, documents[1]],
            chunks,
            manifest,
        )


def test_validate_corpus_metadata_rejects_non_contiguous_page_indices():
    documents, chunks, manifest = make_valid_corpus()
    invalid_second_chunk = chunks[1].model_copy(
        update={"chunk_index": 2}
    )

    invalid_chunks = [
        chunks[0],
        invalid_second_chunk,
        chunks[2],
    ]

    with pytest.raises(ValueError, match="start at zero and be contiguous"):
        validate_corpus_metadata(
            documents,
            invalid_chunks,
            manifest,
        )
def test_validate_corpus_metadata_rejects_duplicate_page_indices():
    documents, chunks, manifest = make_valid_corpus()

    duplicate_index_chunk = chunks[1].model_copy(
        update={"chunk_index": 0}
    )

    invalid_chunks = [
        chunks[0],
        duplicate_index_chunk,
        chunks[2],
    ]

    with pytest.raises(ValueError, match="start at zero and be contiguous"):
        validate_corpus_metadata(
            documents,
            invalid_chunks,
            manifest,
        )
