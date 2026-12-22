"""Local-only validation of persisted chunks using the pinned E5 tokenizer."""

from pathlib import Path

from transformers import AutoTokenizer

from multilingual_rag.embeddings import E5Config
from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.metadata_storage import read_chunk_metadata


def load_pinned_tokenizer(config: E5Config):
    """Load the configured fast tokenizer from the local Hugging Face cache."""
    return AutoTokenizer.from_pretrained(
        config.model_name,
        revision=config.revision,
        local_files_only=True,
        use_fast=True,
    )


def validate_persisted_chunks(
    chunks_path: str | Path,
    tokenizer=None,
    e5_config: E5Config | None = None,
    chunk_config: ChunkConfig | None = None,
) -> dict:
    """Recount persisted chunk tokens without modifying or exposing chunk text."""

    if e5_config is None:
        e5_config = E5Config()

    if chunk_config is None:
        chunk_config = ChunkConfig()

    if not isinstance(e5_config, E5Config):
        raise ValueError("e5_config must be an E5Config")

    if not isinstance(chunk_config, ChunkConfig):
        raise ValueError("chunk_config must be a ChunkConfig")

    if chunk_config.prefix != e5_config.passage_prefix:
        raise ValueError("Chunk and E5 passage prefixes must match")

    if chunk_config.max_tokens > e5_config.max_seq_length:
        raise ValueError("Chunk token limit exceeds the model sequence limit")

    chunks_path = Path(chunks_path)

    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunk metadata file not found: {chunks_path}")

    chunks = read_chunk_metadata(chunks_path)

    if not chunks:
        raise ValueError("Chunk metadata file contains no records")

    if tokenizer is None:
        tokenizer = load_pinned_tokenizer(e5_config)

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer is required")

    tokenizer_max_length = getattr(tokenizer, "model_max_length", None)

    if (
        not isinstance(tokenizer_max_length, int)
        or isinstance(tokenizer_max_length, bool)
    ):
        raise ValueError("Tokenizer must expose a valid model_max_length")

    if tokenizer_max_length != e5_config.max_seq_length:
        raise ValueError(
            "Tokenizer model_max_length does not match E5 configuration"
        )

    failures = []

    for chunk in chunks:
        encoding = tokenizer(
            e5_config.passage_prefix + chunk.text,
            add_special_tokens=True,
            truncation=False,
        )

        actual_count = len(encoding["input_ids"])
        issues = []

        if actual_count != chunk.token_count:
            issues.append("persisted_token_count_mismatch")

        if actual_count > chunk_config.max_tokens:
            issues.append("chunk_token_limit_exceeded")

        if actual_count > e5_config.max_seq_length:
            issues.append("model_sequence_limit_exceeded")

        if issues:
            failures.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "persisted_token_count": chunk.token_count,
                    "actual_token_count": actual_count,
                    "issues": issues,
                }
            )

    return {
        "chunks_checked": len(chunks),
        "passed": len(chunks) - len(failures),
        "failed": len(failures),
        "failures": failures,
        "max_chunk_tokens": chunk_config.max_tokens,
        "model_max_seq_length": e5_config.max_seq_length,
    }
