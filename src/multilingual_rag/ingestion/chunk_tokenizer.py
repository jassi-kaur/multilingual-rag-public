"""Tokenizer adapter for safe page-level chunking."""

from dataclasses import dataclass
from typing import Any

from multilingual_rag.ingestion.chunk_config import ChunkConfig


@dataclass(frozen=True)
class TokenizedText:
    """Token IDs and source-character offsets for original page text."""

    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]


class TokenizerAdapter:
    """Provides source offsets and exact prefixed input-token counts."""

    def __init__(self, tokenizer: Any, config: ChunkConfig) -> None:
        if not isinstance(config, ChunkConfig):
            raise ValueError("config must be a ChunkConfig")

        if tokenizer is None:
            raise ValueError("tokenizer cannot be None")

        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("A fast tokenizer with offset mapping is required")

        self.tokenizer = tokenizer
        self.config = config

        tokenizer_max_length = getattr(tokenizer, "model_max_length", None)

        if (
            not isinstance(tokenizer_max_length, int)
            or isinstance(tokenizer_max_length, bool)
        ):
            raise ValueError("Tokenizer must expose a valid model_max_length")

        if config.max_tokens > tokenizer_max_length:
            raise ValueError(
                "max_tokens cannot exceed the tokenizer model_max_length"
            )

        prefix_encoding = tokenizer(
            config.prefix,
            add_special_tokens=True,
            truncation=False,
        )

        self._prefix_overhead = len(prefix_encoding["input_ids"])
        self._text_token_budget = (
            config.max_tokens - self._prefix_overhead
        )

        config.validate_text_token_budget(self._text_token_budget)

    @property
    def text_token_budget(self) -> int:
        """Return the conservative token budget for original page text."""
        return self._text_token_budget

    @property
    def prefix_overhead(self) -> int:
        """Return prefix tokens plus special tokens."""
        return self._prefix_overhead

    def tokenize_text(self, text: str) -> TokenizedText:
        """Tokenize original text without prefix or special tokens."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")

        encoding = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        return TokenizedText(
            input_ids=tuple(encoding["input_ids"]),
            offsets=tuple(
                (start, end)
                for start, end in encoding["offset_mapping"]
            ),
        )

    def count_total_tokens(self, text: str) -> int:
        """Count the exact model-input tokens after adding the prefix."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")

        encoding = self.tokenizer(
            self.config.prefix + text,
            add_special_tokens=True,
            truncation=False,
        )

        return len(encoding["input_ids"])

    def fits_model_input(self, text: str) -> bool:
        """Return whether prefixed text fits the configured token limit."""
        return self.count_total_tokens(text) <= self.config.max_tokens
