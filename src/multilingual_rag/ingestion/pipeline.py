"""Reproducible end-to-end corpus ingestion pipeline."""

from pathlib import Path

from multilingual_rag.ingestion.enrich_metadata import (
    build_enriched_document,
)
from multilingual_rag.ingestion.manifest import (
    build_corpus_manifest,
    write_corpus_manifest,
)
from multilingual_rag.ingestion.metadata_storage import (
    write_corpus_metadata_jsonl,
)
from multilingual_rag.ingestion.metadata_validation import (
    validate_corpus_metadata,
)
from multilingual_rag.ingestion.manifest import (
    build_corpus_manifest,
    compute_sha256,
    generate_document_id,
    load_corpus_sources,
    write_corpus_manifest,
)

def list_document_provenance(
    documents_dir: str | Path,
    sources_path: str | Path,
) -> list[dict]:
    """List PDF identities and whether provenance entries exist."""

    documents_dir = Path(documents_dir)
    sources = load_corpus_sources(sources_path)

    if not documents_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory does not exist: {documents_dir}"
        )

    if not documents_dir.is_dir():
        raise NotADirectoryError(
            f"Corpus path is not a directory: {documents_dir}"
        )

    pdf_paths = sorted(
        documents_dir.rglob("*.pdf"),
        key=lambda path: path.relative_to(documents_dir).as_posix().lower(),
    )

    if not pdf_paths:
        raise ValueError(
            f"No PDF files found in corpus directory: {documents_dir}"
        )

    results = []

    for pdf_path in pdf_paths:
        sha256 = compute_sha256(pdf_path)
        document_id = generate_document_id(sha256)

        results.append({
            "document_id": document_id,
            "filename": pdf_path.name,
            "path": pdf_path.relative_to(documents_dir).as_posix(),
            "provenance_status": (
                "matched" if document_id in sources else "missing"
            ),
        })

    return results

def run_ingestion(
    documents_dir: str | Path,
    sources_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    tokenizer_adapter,
    sort: bool = False,
    overwrite: bool = False,
) -> dict:
    """Build, validate, and persist a complete corpus ingestion run."""

    if not isinstance(sort, bool):
        raise ValueError("sort must be a boolean")

    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    documents_dir = Path(documents_dir)
    sources_path = Path(sources_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    documents_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"

    output_paths = {
        manifest_path.resolve(),
        documents_path.resolve(),
        chunks_path.resolve(),
    }

    if len(output_paths) != 3:
        raise ValueError("manifest and metadata output paths must be distinct")

    pdf_paths = sorted(
        documents_dir.rglob("*.pdf"),
        key=lambda path: path.relative_to(documents_dir).as_posix().lower(),
    )

    input_paths = {sources_path.resolve()}
    input_paths.update(path.resolve() for path in pdf_paths)

    if output_paths & input_paths:
        raise ValueError(
            "output paths must not overwrite corpus input files"
        )

    if not overwrite:
        existing = [
            path
            for path in (
                manifest_path,
                documents_path,
                chunks_path,
            )
            if path.exists()
        ]

        if existing:
            names = ", ".join(str(path) for path in existing)
            raise FileExistsError(
                f"Ingestion output files already exist: {names}"
            )

    manifest_records = build_corpus_manifest(
        documents_dir=documents_dir,
        sources_path=sources_path,
    )


    if len(pdf_paths) != len(manifest_records):
        raise ValueError(
            "PDF count does not match generated manifest record count"
        )

    enriched_documents = []

    for pdf_path in pdf_paths:
        enriched = build_enriched_document(
            pdf_path=pdf_path,
            manifest_records=manifest_records,
            tokenizer_adapter=tokenizer_adapter,
            sort=sort,
        )
        enriched_documents.append(enriched)

    documents = [
        item["document"]
        for item in enriched_documents
    ]

    chunks = [
        chunk
        for item in enriched_documents
        for chunk in item["chunks"]
    ]

    validate_corpus_metadata(
        documents=documents,
        chunks=chunks,
        manifest_records=manifest_records,
    )

    metadata_paths = write_corpus_metadata_jsonl(
        enriched_documents=enriched_documents,
        output_dir=output_dir,
        overwrite=overwrite,
    )

    write_corpus_manifest(
        records=manifest_records,
        output_path=manifest_path,
    )

    return {
        "manifest_path": manifest_path,
        "documents_path": metadata_paths["documents"],
        "chunks_path": metadata_paths["chunks"],
        "document_count": len(documents),
        "chunk_count": len(chunks),
    }

def main() -> None:
    """Run corpus ingestion from the command line."""
    import argparse

    from multilingual_rag.ingestion.chunk_config import ChunkConfig
    from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
    from multilingual_rag.ingestion.manifest import PROJECT_ROOT

    parser = argparse.ArgumentParser(
        description="Run reproducible multilingual RAG corpus ingestion."
    )
    parser.add_argument(
        "--list-provenance",
        action="store_true",
        help="List PDF document IDs and provenance status without ingestion.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load the tokenizer only from locally cached files.",
    )
    parser.add_argument(
        "--sort",
        action="store_true",
        help="Use PyMuPDF sorted text extraction.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be replaced.",
    )

    args = parser.parse_args()

    documents_dir = PROJECT_ROOT / "documents"
    sources_path = PROJECT_ROOT / "configs" / "corpus_sources.json"

    if args.list_provenance:
        results = list_document_provenance(
            documents_dir,
            sources_path,
        )

        for item in results:
            print(
                f"{item['provenance_status'].upper():7} "
                f"{item['document_id']}  {item['path']}"
            )

        missing_count = sum(
            item["provenance_status"] == "missing"
            for item in results
        )
        print(f"\nDocuments: {len(results)}")
        print(f"Missing provenance: {missing_count}")
        return

    config = ChunkConfig()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_name,
        use_fast=True,
        local_files_only=args.local_files_only,
    )

    tokenizer_adapter = TokenizerAdapter(tokenizer, config)

    result = run_ingestion(
        documents_dir=documents_dir,
        sources_path=sources_path,
        manifest_path=PROJECT_ROOT / "configs" / "corpus_manifest.json",
        output_dir=PROJECT_ROOT / "datasets" / "processed" / "metadata",
        tokenizer_adapter=tokenizer_adapter,
        sort=args.sort,
        overwrite=args.overwrite,
    )

    print("Ingestion completed successfully.")
    print(f"Documents: {result['document_count']}")
    print(f"Chunks: {result['chunk_count']}")
    print(f"Manifest: {result['manifest_path']}")
    print(f"Documents metadata: {result['documents_path']}")
    print(f"Chunks metadata: {result['chunks_path']}")


if __name__ == "__main__":
    main()