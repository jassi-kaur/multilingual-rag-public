"""Pinned configuration for multilingual E5 embeddings."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class E5Config:
    """Immutable, validated configuration for multilingual E5-small."""

    model_name: str = "intfloat/multilingual-e5-small"
    revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    embedding_dimension: int = 384
    max_seq_length: int = 512
    device: str = "cpu"
    dtype: str = "float32"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    normalize_embeddings: bool = True
    local_files_only: bool = True
    batch_size: int = 16

    def __post_init__(self) -> None:
        """Validate all configuration values at construction."""

        string_fields = {
            "model_name": self.model_name,
            "revision": self.revision,
            "device": self.device,
            "dtype": self.dtype,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }

        for field_name, value in string_fields.items():
            if not isinstance(value, str):
                raise ValueError(f"{field_name} must be a string")

        if self.model_name != "intfloat/multilingual-e5-small":
            raise ValueError("Unsupported model_name")

        if re.fullmatch(r"[0-9a-f]{40}", self.revision) is None:
            raise ValueError(
                "revision must contain exactly 40 lowercase hexadecimal characters"
            )

        integer_fields = {
            "embedding_dimension": self.embedding_dimension,
            "max_seq_length": self.max_seq_length,
            "batch_size": self.batch_size,
        }

        for field_name, value in integer_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{field_name} must be an integer")

        if self.embedding_dimension != 384:
            raise ValueError("embedding_dimension must be exactly 384")

        if self.max_seq_length != 512:
            raise ValueError("max_seq_length must be exactly 512")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.device != "cpu":
            raise ValueError("Only cpu device is supported")

        if self.dtype != "float32":
            raise ValueError("Only float32 dtype is supported")

        if self.query_prefix != "query: ":
            raise ValueError("Unsupported query_prefix")

        if self.passage_prefix != "passage: ":
            raise ValueError("Unsupported passage_prefix")

        if not isinstance(self.normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be a boolean")

        if self.normalize_embeddings is not True:
            raise ValueError("normalize_embeddings must be True")

        if not isinstance(self.local_files_only, bool):
            raise ValueError("local_files_only must be a boolean")

        if self.local_files_only is not True:
            raise ValueError("local_files_only must be True")
