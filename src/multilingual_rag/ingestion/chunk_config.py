"""Validated configuration for page-level text chunking."""

from dataclasses import dataclass


MODEL_MAX_SEQUENCE_LENGTH = 512
CHUNKER_VERSION = "0.1"


@dataclass(frozen=True)
class ChunkConfig:
    """Immutable settings for multilingual E5 passage chunking."""

    tokenizer_name: str = "intfloat/multilingual-e5-small"
    max_tokens: int = 450
    overlap_tokens: int = 50
    prefix: str = "passage: "
    snap_to_whitespace: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer_name, str):
            raise ValueError("tokenizer_name must be a string")

        if not self.tokenizer_name.strip():
            raise ValueError("tokenizer_name cannot be empty")

        if (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
        ):
            raise ValueError("max_tokens must be an integer")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if self.max_tokens > MODEL_MAX_SEQUENCE_LENGTH:
            raise ValueError(
                f"max_tokens cannot exceed {MODEL_MAX_SEQUENCE_LENGTH}"
            )

        if (
            not isinstance(self.overlap_tokens, int)
            or isinstance(self.overlap_tokens, bool)
        ):
            raise ValueError("overlap_tokens must be an integer")

        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative")

        if not isinstance(self.prefix, str):
            raise ValueError("prefix must be a string")

        if not isinstance(self.snap_to_whitespace, bool):
            raise ValueError("snap_to_whitespace must be a boolean")

    def validate_text_token_budget(self, text_token_budget: int) -> None:
        """Validate overlap against the tokenizer-derived text budget."""
        if (
            not isinstance(text_token_budget, int)
            or isinstance(text_token_budget, bool)
        ):
            raise ValueError("text_token_budget must be an integer")

        if text_token_budget <= 0:
            raise ValueError("text_token_budget must be positive")

        if self.overlap_tokens >= text_token_budget:
            raise ValueError(
                "overlap_tokens must be smaller than text_token_budget"
            )
