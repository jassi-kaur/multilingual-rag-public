import hashlib
import json


def generate_chunk_id(
    document_id: str,
    chunk: dict,
) -> str:
    """Generate a deterministic ID from document and chunk identity."""

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")

    if not isinstance(chunk, dict):
        raise ValueError("chunk must be a dictionary")

    required_fields = (
        "page_number",
        "chunk_index",
        "start_char",
        "end_char",
        "text",
    )

    missing_fields = [
        field for field in required_fields
        if field not in chunk
    ]

    if missing_fields:
        raise ValueError(
            f"chunk is missing required fields: {', '.join(missing_fields)}"
        )

    page_number = chunk["page_number"]
    chunk_index = chunk["chunk_index"]
    start_char = chunk["start_char"]
    end_char = chunk["end_char"]
    text = chunk["text"]

    integer_fields = {
        "page_number": page_number,
        "chunk_index": chunk_index,
        "start_char": start_char,
        "end_char": end_char,
    }

    for field, value in integer_fields.items():
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(f"{field} must be a non-negative integer")

    if page_number == 0:
        raise ValueError("page_number must be positive")

    if end_char <= start_char:
        raise ValueError("end_char must be greater than start_char")

    if not isinstance(text, str) or not text:
        raise ValueError("text must be a non-empty string")

    payload = {
        "document_id": document_id,
        "page_number": page_number,
        "chunk_index": chunk_index,
        "start_char": start_char,
        "end_char": end_char,
        "text": text,
    }

    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    digest = hashlib.sha256(canonical_payload).hexdigest()

    return f"chunk_{digest}"
