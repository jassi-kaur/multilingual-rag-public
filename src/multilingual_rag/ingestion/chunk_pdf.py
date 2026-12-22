"""Document-level PDF extraction and page-level chunking integration."""

from pathlib import Path

from multilingual_rag.ingestion.chunk_config import CHUNKER_VERSION
from multilingual_rag.ingestion.chunk_page import chunk_page
from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
from multilingual_rag.ingestion.pdf_extractor import extract_pdf


def chunk_pdf(
    path: str | Path,
    tokenizer_adapter: TokenizerAdapter,
    sort: bool = False,
) -> dict:
    """Extract a PDF and chunk each page independently."""

    if not isinstance(tokenizer_adapter, TokenizerAdapter):
        raise ValueError("tokenizer_adapter must be a TokenizerAdapter")

    if not isinstance(sort, bool):
        raise ValueError("sort must be a boolean")

    extracted = extract_pdf(path, sort=sort)

    config = tokenizer_adapter.config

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

        chunks.extend(page_chunks)

    return {
        "source": extracted["source"],
        "file_path": extracted["file_path"],
        "page_count": extracted["page_count"],
        "metadata": extracted["metadata"],
        "extraction_config": extracted["extraction_config"],
        "chunking_config": {
            "chunker_version": CHUNKER_VERSION,
            "tokenizer_name": config.tokenizer_name,
            "max_tokens": config.max_tokens,
            "overlap_tokens": config.overlap_tokens,
            "prefix": config.prefix,
            "snap_to_whitespace": config.snap_to_whitespace,
        },
        "chunks": chunks,
        "chunk_count": len(chunks),
        "pages_with_chunks": pages_with_chunks,
        "empty_pages": empty_pages,
    }
