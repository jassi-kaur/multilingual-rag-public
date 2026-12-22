from collections import defaultdict

from multilingual_rag.ingestion.metadata_schema import (
    ChunkMetadata,
    DocumentMetadata,
)


def validate_corpus_metadata(
    documents: list[DocumentMetadata],
    chunks: list[ChunkMetadata],
    manifest_records: list[dict],
) -> None:
    """Validate consistency across document, chunk, and manifest records."""

    if not isinstance(documents, list):
        raise ValueError("documents must be a list")

    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list")

    if not isinstance(manifest_records, list):
        raise ValueError("manifest_records must be a list")

    if not documents or not manifest_records:
        raise ValueError(
            "documents and manifest_records must not be empty"
        )

    if any(not isinstance(item, DocumentMetadata) for item in documents):
        raise ValueError("every document must be DocumentMetadata")

    if any(not isinstance(item, ChunkMetadata) for item in chunks):
        raise ValueError("every chunk must be ChunkMetadata")

    if any(not isinstance(item, dict) for item in manifest_records):
        raise ValueError("every manifest record must be a dictionary")

    documents_by_id = {}

    for document in documents:
        if document.document_id in documents_by_id:
            raise ValueError("duplicate document_id in metadata")

        documents_by_id[document.document_id] = document

    manifest_by_id = {}

    for record in manifest_records:
        document_id = record.get("document_id")

        if (
            not isinstance(document_id, str)
            or len(document_id) != 68
            or not document_id.startswith("doc_")
            or any(
                character not in "0123456789abcdef"
                for character in document_id[4:]
            )
        ):
            raise ValueError("manifest record has an invalid document_id")

        sha256 = record.get("sha256")
        filename = record.get("filename")
        page_count = record.get("page_count")

        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError("manifest record has an invalid SHA256")

        if document_id != f"doc_{sha256}":
            raise ValueError("manifest document_id does not match SHA256")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("manifest record has an invalid filename")

        if type(page_count) is not int or page_count <= 0:
            raise ValueError("manifest record has an invalid page_count")

        if document_id in manifest_by_id:
            raise ValueError("duplicate document_id in manifest")

        manifest_by_id[document_id] = record

    if set(documents_by_id) != set(manifest_by_id):
        raise ValueError(
            "document metadata IDs do not match manifest document IDs"
        )

    for document_id, document in documents_by_id.items():
        manifest = manifest_by_id[document_id]

        if document.source != manifest.get("filename"):
            raise ValueError(
                f"document source does not match manifest filename: "
                f"{document_id}"
            )

        if document.sha256 != manifest.get("sha256"):
            raise ValueError(
                f"document SHA256 does not match manifest: {document_id}"
            )

        if document.page_count != manifest.get("page_count"):
            raise ValueError(
                f"document page_count does not match manifest: {document_id}"
            )

        if manifest.get("document_id") != f"doc_{document.sha256}":
            raise ValueError(
                f"manifest document identity does not match SHA256: "
                f"{document_id}"
            )

    seen_chunk_ids = set()
    chunks_by_document = defaultdict(list)

    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            raise ValueError("duplicate chunk_id in corpus")

        seen_chunk_ids.add(chunk.chunk_id)

        document = documents_by_id.get(chunk.document_id)

        if document is None:
            raise ValueError(
                f"chunk references unknown document: {chunk.document_id}"
            )

        if chunk.source != document.source:
            raise ValueError(
                f"chunk source does not match parent document: "
                f"{chunk.chunk_id}"
            )

        if chunk.page_number > document.page_count:
            raise ValueError(
                f"chunk page_number exceeds document page_count: "
                f"{chunk.chunk_id}"
            )

        chunks_by_document[chunk.document_id].append(chunk)

    for document_id, document in documents_by_id.items():
        document_chunks = chunks_by_document[document_id]

        if len(document_chunks) != document.chunk_count:
            raise ValueError(
                f"actual chunk count does not match document chunk_count: "
                f"{document_id}"
            )

        pages_with_chunks = {
            chunk.page_number for chunk in document_chunks
        }

        if len(pages_with_chunks) != document.pages_with_chunks:
            raise ValueError(
                f"actual pages with chunks do not match document metadata: "
                f"{document_id}"
            )

        if document.page_count - len(pages_with_chunks) != document.empty_pages:
            raise ValueError(
                f"actual empty page count does not match document metadata: "
                f"{document_id}"
            )

        chunks_by_page = defaultdict(list)

        for chunk in document_chunks:
            chunks_by_page[chunk.page_number].append(chunk)

        for page_number, page_chunks in chunks_by_page.items():
            indices = sorted(chunk.chunk_index for chunk in page_chunks)

            if indices != list(range(len(indices))):
                raise ValueError(
                    f"chunk indices must start at zero and be contiguous "
                    f"within document page {page_number}: {document_id}"
                )
