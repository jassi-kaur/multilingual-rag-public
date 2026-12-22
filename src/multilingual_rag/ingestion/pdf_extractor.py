from pathlib import Path

import pymupdf

from multilingual_rag.ingestion.page_diagnostics import diagnose_page
from multilingual_rag.ingestion.text_cleaner import (
    CLEANING_PIPELINE_VERSION,
    CLEANING_POLICY_VERSION,
    clean_text_with_audit,
)


def extract_page_structure(page, sort: bool = False) -> dict:
    """Extract page structure while preserving PyMuPDF's original hierarchy."""

    raw_structure = page.get_text("dict", sort=sort)

    blocks = []

    for block_index, raw_block in enumerate(raw_structure["blocks"]):
        block = {
            "block_index": block_index,
            "block_type": raw_block["type"],
            "bbox": list(raw_block["bbox"]),
        }

        if raw_block["type"] == 0:
            lines = []

            for line_index, raw_line in enumerate(raw_block["lines"]):
                spans = []

                for raw_span in raw_line["spans"]:
                    spans.append(
                        {
                            "text": raw_span["text"],
                            "font": raw_span["font"],
                            "size": raw_span["size"],
                            "flags": raw_span["flags"],
                            "color": raw_span["color"],
                            "bbox": list(raw_span["bbox"]),
                        }
                    )

                lines.append(
                    {
                        "line_index": line_index,
                        "bbox": list(raw_line["bbox"]),
                        "spans": spans,
                    }
                )

            block["lines"] = lines

        blocks.append(block)

    return {"blocks": blocks}


def extract_pdf(path: str | Path, sort: bool = False) -> dict:
    """Extract raw and cleaned text, metadata, and page diagnostics from a PDF."""

    path = Path(path)

    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise PermissionError(
                f"PDF requires a password: {path.name}"
            )
        if len(document) == 0:
            raise ValueError(
                f"PDF has zero pages: {path.name}"
            )

        raw_metadata = document.metadata or {}

        metadata = {
            "title": raw_metadata.get("title") or None,
            "author": raw_metadata.get("author") or None,
            "subject": raw_metadata.get("subject") or None,
            "keywords": raw_metadata.get("keywords") or None,
            "creation_date": raw_metadata.get("creationDate") or None,
            "modification_date": raw_metadata.get("modDate") or None,
        }

        pages = []

        for page_index, page in enumerate(document):
            try:
                text = page.get_text("text", sort=sort)
                structure = extract_page_structure(page, sort=sort)
                cleaning_result = clean_text_with_audit(text)
                diagnostics = diagnose_page(page)
            except Exception as error:
                raise RuntimeError(
                    f"Extraction or diagnostics failed on page "
                    f"{page_index + 1} of {path.name}"
                ) from error

            pages.append(
                {
                    "page_number": page_index + 1,
                    "text": text,
                    "cleaned_text": cleaning_result["cleaned_text"],
                    "cleaning": cleaning_result["audit"],
                    "structure": structure,
                    **diagnostics,
                }
            )

        return {
            "source": path.name,
            "file_path": str(path),
            "page_count": len(document),
            "metadata": metadata,
            "extraction_config": {
                "sort": sort,
                "pymupdf_version": pymupdf.version[0],
                "mupdf_version": pymupdf.version[1],
                "cleaning_pipeline_version": CLEANING_PIPELINE_VERSION,
                "cleaning_policy_version": CLEANING_POLICY_VERSION,
            },
            "pages": pages,
        }
