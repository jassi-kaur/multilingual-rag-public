import hashlib
import json
from pathlib import Path
import pymupdf
import os
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def compute_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hash of a file incrementally."""
    path = Path(path)
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def generate_document_id(sha256: str) -> str:
    """Generate a deterministic document ID from a SHA-256 hash."""
    return f"doc_{sha256}"


def extract_pdf_metadata(path: str | Path) -> dict:
    """Extract and normalize metadata from a PDF."""
    path = Path(path)

    with pymupdf.open(path) as document:
        raw_metadata = document.metadata or {}

        return {
            "title": raw_metadata.get("title") or None,
            "subject": raw_metadata.get("subject") or None,
            "keywords": raw_metadata.get("keywords") or None,
            "creation_date": raw_metadata.get("creationDate") or None,
            "modification_date": raw_metadata.get("modDate") or None,
        }


def normalize_project_path(
    path: str | Path,
    project_root: str | Path = PROJECT_ROOT,
) -> str:
    """Return a project-relative path using POSIX separators."""
    path = Path(path).resolve()
    project_root = Path(project_root).resolve()

    try:
        relative_path = path.relative_to(project_root)
    except ValueError as error:
        raise ValueError(
            f"Path is outside the project root: {path}"
        ) from error

    return relative_path.as_posix()

def build_document_record(
    path: str | Path,
    source_info: dict | None = None,
) -> dict:
    """Build a deterministic catalog record for a valid PDF."""
    path = Path(path).resolve()

    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise PermissionError(f"PDF requires a password: {path.name}")
        if len(document) == 0:
            raise ValueError(f"PDF has zero pages: {path.name}")
        page_count = len(document)

    sha256 = compute_sha256(path)

    record = {
        "document_id": generate_document_id(sha256),
        "filename": path.name,
        "path": normalize_project_path(path),
        "sha256": sha256,
        "file_size_bytes": path.stat().st_size,
        "page_count": page_count,
        "metadata": extract_pdf_metadata(path),
        "status": "catalogued",
    }

    return merge_provenance(record, source_info)

def load_corpus_sources(path: str | Path) -> dict:
    """Load manually maintained corpus provenance from a JSON file."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        sources = json.load(file)

    if not isinstance(sources, dict):
        raise ValueError("Corpus sources must be a JSON object")

    for document_id, source_info in sources.items():
        valid_document_id = (
            isinstance(document_id, str)
            and document_id.startswith("doc_")
            and len(document_id) == 68
            and all(
                character in "0123456789abcdef"
                for character in document_id[4:]
            )
        )

        if not valid_document_id:
            raise ValueError(
                f"Invalid provenance document ID: {document_id!r}"
            )

        if not isinstance(source_info, dict):
            raise ValueError(
                f"Provenance entry for {document_id!r} must be a JSON object"
            )

        provenance_fields = (
            "source_origin",
            "license",
            "citation",
            "doi",
            "pmcid",
            "source_url",
            "license_url",
            "download_date",
        )

        for field in provenance_fields:
            if field in source_info and not isinstance(
                source_info[field], str
            ):
                raise ValueError(
                    f"{field} for {document_id!r} must be a string"
                )

    return sources

def merge_provenance(record: dict, source_info: dict | None = None) -> dict:
    """Merge normalized provenance values into a document record."""
    source_info = source_info or {}

    optional_fields = (
        "citation",
        "doi",
        "pmcid",
        "source_url",
        "license_url",
        "download_date",
    )

    provenance = {
        "source_origin": source_info.get("source_origin") or "unknown",
        "license": source_info.get("license") or "unknown",
    }

    provenance.update({
        field: source_info[field]
        for field in optional_fields
        if field in source_info
    })

    return {
        **record,
        **provenance,
    }



def build_corpus_manifest(
    documents_dir: str | Path,
    sources_path: str | Path,
) -> list[dict]:
    """Build a deterministic manifest for all PDFs in a corpus directory."""
    documents_dir = Path(documents_dir)

    if not documents_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory does not exist: {documents_dir}"
        )

    if not documents_dir.is_dir():
        raise NotADirectoryError(
            f"Corpus path is not a directory: {documents_dir}"
        )

    sources = load_corpus_sources(sources_path)

    pdf_paths = sorted(
        documents_dir.rglob("*.pdf"),
        key=lambda path: path.relative_to(documents_dir).as_posix().lower(),
    )
    if not pdf_paths:
        raise ValueError(
            f"No PDF files found in corpus directory: {documents_dir}"
        )

    records = []
    seen_hashes = {}
    seen_document_ids = set()

    for pdf_path in pdf_paths:
        record = build_document_record(pdf_path)
        document_id = record["document_id"]

        record = merge_provenance(
            record,
            sources.get(document_id, {}),
        )

        sha256 = record["sha256"]

        if sha256 in seen_hashes:
            raise ValueError(
                "Duplicate PDF content detected: "
                f"{seen_hashes[sha256]} and {pdf_path.name}"
            )

        seen_hashes[sha256] = pdf_path.name
        seen_document_ids.add(document_id)
        records.append(record)

    orphan_document_ids = sorted(set(sources) - seen_document_ids)

    if orphan_document_ids:
        raise ValueError(
            "Provenance entries do not match any document ID in the corpus: "
            f"{', '.join(orphan_document_ids)}"
        )

    return records

def write_corpus_manifest(
    records: list[dict],
    output_path: str | Path,
) -> None:
    """Write manifest records to JSON using safe file replacement."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            json.dump(
                records,
                temporary_file,
                indent=2,
                ensure_ascii=False,
            )
            temporary_file.write("\n")

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

def main() -> None:
    """Build and write the corpus manifest."""
    documents_dir = PROJECT_ROOT / "documents"
    sources_path = PROJECT_ROOT / "configs" / "corpus_sources.json"

    records = build_corpus_manifest(
        documents_dir,
        sources_path,
    )

    output_path = PROJECT_ROOT / "configs" / "corpus_manifest.json"

    write_corpus_manifest(records, output_path)

    print(
        f"Manifest generated successfully: {output_path}"
    )
    print(f"Documents catalogued: {len(records)}")


if __name__ == "__main__":
    main()
