import json
import os
import tempfile
from pathlib import Path

from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    DocumentMetadata,
)
from multilingual_rag.ingestion.metadata_validation import (
    validate_corpus_metadata,
)

def _write_temporary_jsonl(records: list, path: Path) -> Path:
    """Write validated Pydantic records to a temporary UTF-8 JSONL file."""
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            for record in records:
                temporary_file.write(
                    record.model_dump_json(ensure_ascii=False) + "\n"
                )

        return temporary_path

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def write_metadata_jsonl(
    enriched_metadata: dict,
    output_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Persist enriched metadata as separate document and chunk JSONL files."""
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    if not isinstance(enriched_metadata, dict):
        raise ValueError("enriched_metadata must be a dictionary")

    document = enriched_metadata.get("document")
    chunks = enriched_metadata.get("chunks")

    if not isinstance(document, DocumentMetadata):
        raise ValueError("document must be DocumentMetadata")

    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list")

    if any(not isinstance(chunk, ChunkMetadata) for chunk in chunks):
        raise ValueError("every chunk must be ChunkMetadata")

    if document.chunk_count != len(chunks):
        raise ValueError("document chunk_count must match the chunks list")

    if any(chunk.document_id != document.document_id for chunk in chunks):
        raise ValueError("all chunks must belong to the document")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"

    final_paths = (document_path, chunks_path)

    if not overwrite:
        existing = [path.name for path in final_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Metadata files already exist: {', '.join(existing)}"
            )

    temporary_paths = []

    try:
        temporary_document = _write_temporary_jsonl(
            [document],
            document_path,
        )
        temporary_paths.append(temporary_document)

        temporary_chunks = _write_temporary_jsonl(
            chunks,
            chunks_path,
        )
        temporary_paths.append(temporary_chunks)

        os.replace(temporary_document, document_path)
        temporary_paths.remove(temporary_document)

        os.replace(temporary_chunks, chunks_path)
        temporary_paths.remove(temporary_chunks)

    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    return {
        "documents": document_path,
        "chunks": chunks_path,
    }


def write_corpus_metadata_jsonl(
    enriched_documents: list[dict],
    output_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Persist metadata for multiple documents in two JSONL files."""
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    if not isinstance(enriched_documents, list) or not enriched_documents:
        raise ValueError("enriched_documents must be a non-empty list")

    documents = []
    chunks = []
    seen_document_ids = set()
    seen_chunk_ids = set()

    for enriched in enriched_documents:
        if not isinstance(enriched, dict):
            raise ValueError("every enriched item must be a dictionary")

        document = enriched.get("document")
        document_chunks = enriched.get("chunks")

        if not isinstance(document, DocumentMetadata):
            raise ValueError("document must be DocumentMetadata")

        if not isinstance(document_chunks, list):
            raise ValueError("chunks must be a list")

        if any(
            not isinstance(chunk, ChunkMetadata)
            for chunk in document_chunks
        ):
            raise ValueError("every chunk must be ChunkMetadata")

        if document.document_id in seen_document_ids:
            raise ValueError("duplicate document_id in corpus")

        seen_document_ids.add(document.document_id)

        if document.chunk_count != len(document_chunks):
            raise ValueError(
                "document chunk_count must match its chunks list"
            )

        if any(
            chunk.document_id != document.document_id
            for chunk in document_chunks
        ):
            raise ValueError("all chunks must belong to their document")

        for chunk in document_chunks:
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError("duplicate chunk_id in corpus")

            seen_chunk_ids.add(chunk.chunk_id)

        documents.append(document)
        chunks.extend(document_chunks)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"

    final_paths = (document_path, chunks_path)

    if not overwrite:
        existing = [path.name for path in final_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Metadata files already exist: {', '.join(existing)}"
            )

    temporary_paths = []

    try:
        temporary_document = _write_temporary_jsonl(
            documents,
            document_path,
        )
        temporary_paths.append(temporary_document)

        temporary_chunks = _write_temporary_jsonl(
            chunks,
            chunks_path,
        )
        temporary_paths.append(temporary_chunks)

        os.replace(temporary_document, document_path)
        temporary_paths.remove(temporary_document)

        os.replace(temporary_chunks, chunks_path)
        temporary_paths.remove(temporary_chunks)

    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    return {
        "documents": document_path,
        "chunks": chunks_path,
    }


def _read_jsonl(path: str | Path, model_class: type) -> list:
    """Read JSONL records and validate each line against its Pydantic model."""
    path = Path(path)
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(
                    f"Blank JSONL record at line {line_number}"
                )

            try:
                records.append(model_class.model_validate_json(line))
            except Exception as exc:
                raise ValueError(
                    f"Invalid metadata at line {line_number} in {path.name}"
                ) from exc

    return records


def read_document_metadata(path: str | Path) -> list[DocumentMetadata]:
    """Read and validate document metadata JSONL records."""
    return _read_jsonl(path, DocumentMetadata)


def read_chunk_metadata(path: str | Path) -> list[ChunkMetadata]:
    """Read and validate chunk metadata JSONL records."""
    return _read_jsonl(path, ChunkMetadata)

def read_and_validate_corpus_metadata(
    documents_path: str | Path,
    chunks_path: str | Path,
    manifest_path: str | Path,
) -> dict:
    """Read persisted corpus metadata and validate cross-file consistency."""

    documents = read_document_metadata(documents_path)
    chunks = read_chunk_metadata(chunks_path)

    manifest_path = Path(manifest_path)

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest_records = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid corpus manifest JSON") from exc

    if not isinstance(manifest_records, list):
        raise ValueError("Corpus manifest must contain a JSON array")

    validate_corpus_metadata(
        documents,
        chunks,
        manifest_records,
    )

    return {
        "documents": documents,
        "chunks": chunks,
        "manifest": manifest_records,
    }