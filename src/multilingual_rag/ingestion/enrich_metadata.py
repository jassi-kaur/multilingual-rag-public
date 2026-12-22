from pathlib import Path

from multilingual_rag.ingestion.chunk_config import CHUNKER_VERSION
from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.chunk_page import chunk_page
from multilingual_rag.ingestion.document_identity import (
    resolve_document_identity,
)
from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    ChunkingConfig,
    DocumentMetadata,
    ExtractionConfig,
    PageDiagnostics,
    ProvenanceMetadata,
)
from multilingual_rag.ingestion.pdf_extractor import extract_pdf
from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter


def build_enriched_document(
    pdf_path: str | Path,
    manifest_records: list[dict],
    tokenizer_adapter: TokenizerAdapter,
    sort: bool = False,
) -> dict:
    """Build validated document and chunk metadata without changing Stage 6."""

    if not isinstance(tokenizer_adapter, TokenizerAdapter):
        raise ValueError("tokenizer_adapter must be a TokenizerAdapter")

    if not isinstance(sort, bool):
        raise ValueError("sort must be a boolean")

    manifest_record = resolve_document_identity(
        pdf_path,
        manifest_records,
    )

    extracted = extract_pdf(pdf_path, sort=sort)

    config = tokenizer_adapter.config

    extraction_config = ExtractionConfig.model_validate(
        extracted["extraction_config"]
    )

    chunking_config = ChunkingConfig(
        chunker_version=CHUNKER_VERSION,
        tokenizer_name=config.tokenizer_name,
        max_tokens=config.max_tokens,
        overlap_tokens=config.overlap_tokens,
        prefix=config.prefix,
        snap_to_whitespace=config.snap_to_whitespace,
    )

    provenance = ProvenanceMetadata(
        source_origin=manifest_record.get("source_origin") or "unknown",
        license=manifest_record.get("license") or "unknown",
        citation=manifest_record.get("citation"),
        doi=manifest_record.get("doi"),
        pmcid=manifest_record.get("pmcid"),
        source_url=manifest_record.get("source_url"),
        license_url=manifest_record.get("license_url"),
        download_date=manifest_record.get("download_date"),
    )

    chunks = []
    pages_with_chunks = 0
    empty_pages = 0

    for page in extracted["pages"]:
        page_chunks = chunk_page(
            page=page,
            source=extracted["source"],
            tokenizer_adapter=tokenizer_adapter,
        )

        if page_chunks:
            pages_with_chunks += 1
        else:
            empty_pages += 1

        diagnostics = PageDiagnostics(
            classification=page["classification"],
            character_count=page["character_count"],
            low_text=page["low_text"],
            contains_images=page["contains_images"],
            ocr_candidate=page["ocr_candidate"],
            review_recommended=page["review_recommended"],
        )

        for chunk in page_chunks:
            chunk_metadata = ChunkMetadata(
                chunk_id=generate_chunk_id(
                    manifest_record["document_id"],
                    chunk,
                ),
                document_id=manifest_record["document_id"],
                source=chunk["source"],
                page_number=chunk["page_number"],
                chunk_index=chunk["chunk_index"],
                start_char=chunk["start_char"],
                end_char=chunk["end_char"],
                text=chunk["text"],
                token_count=chunk["token_count"],
                page_diagnostics=diagnostics,
            )

            chunks.append(chunk_metadata)

    document_metadata = DocumentMetadata(
        document_id=manifest_record["document_id"],
        source=extracted["source"],
        sha256=manifest_record["sha256"],
        page_count=extracted["page_count"],
        document_metadata=extracted["metadata"],
        provenance=provenance,
        extraction_config=extraction_config,
        chunking_config=chunking_config,
        chunk_count=len(chunks),
        pages_with_chunks=pages_with_chunks,
        empty_pages=empty_pages,
    )

    return {
        "document": document_metadata,
        "chunks": chunks,
    }
