"""Page-level chunking with source offsets and token-limit validation."""

from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter
from multilingual_rag.ingestion.chunk_windows import chunk_token_windows


def chunk_page(
    page: dict,
    source: str,
    tokenizer_adapter: TokenizerAdapter,
) -> list[dict]:
    """Chunk one extracted page using its authoritative cleaned text."""

    if not isinstance(page, dict):
        raise ValueError("page must be a dictionary")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")

    if not isinstance(tokenizer_adapter, TokenizerAdapter):
        raise ValueError("tokenizer_adapter must be a TokenizerAdapter")

    page_number = page.get("page_number")

    if (
        not isinstance(page_number, int)
        or isinstance(page_number, bool)
        or page_number <= 0
    ):
        raise ValueError("page must contain a valid positive page_number")

    if "cleaned_text" not in page:
        raise ValueError("page must contain cleaned_text")

    text = page["cleaned_text"]

    if not isinstance(text, str):
        raise ValueError("cleaned_text must be a string")

    # Empty and whitespace-only pages produce no chunks.
    if not text.strip():
        return []

    tokenized = tokenizer_adapter.tokenize_text(text)
    offsets = list(tokenized.offsets)

    if not offsets:
        raise ValueError(
            "Non-empty page text produced no tokenizer offsets"
        )

    config = tokenizer_adapter.config
    text_token_budget = tokenizer_adapter.text_token_budget

    # The prefix and page text can tokenize non-additively.
    # Reduce the window budget if the exact final input exceeds the limit.
    while True:
        windows = chunk_token_windows(
            text=text,
            offsets=offsets,
            text_token_budget=text_token_budget,
            overlap_tokens=config.overlap_tokens,
            snap_to_whitespace=config.snap_to_whitespace,
        )

        chunk_texts = [
            text[window.start_char:window.end_char]
            for window in windows
        ]

        token_counts = [
            tokenizer_adapter.count_total_tokens(chunk_text)
            for chunk_text in chunk_texts
        ]

        if all(
            count <= config.max_tokens
            for count in token_counts
        ):
            break

        minimum_budget = config.overlap_tokens + 1

        if text_token_budget <= minimum_budget:
            raise RuntimeError(
                "Unable to create chunks within the configured token limit"
            )

        text_token_budget -= 1

    chunks = []

    for chunk_index, (window, chunk_text, token_count) in enumerate(
        zip(windows, chunk_texts, token_counts)
    ):
        chunks.append(
            {
                "source": source,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "start_char": window.start_char,
                "end_char": window.end_char,
                "text": chunk_text,
                "token_count": token_count,
            }
        )

    return chunks
