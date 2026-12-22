
"""Query and passage encoding for the pinned multilingual E5 model."""

import numpy as np

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.model import load_e5_model
from multilingual_rag.embeddings.validation import validate_embeddings


class E5Encoder:
    """Encode queries and passages using the verified multilingual E5 model."""

    def __init__(self, config: E5Config):
        if not isinstance(config, E5Config):
            raise ValueError("config must be an E5Config instance")

        self.config = config
        self.model = load_e5_model(config)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Encode unprefixed query texts."""

        return self._encode(texts, self.config.query_prefix)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode unprefixed passage texts."""

        return self._encode(texts, self.config.passage_prefix)

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        """Validate, prefix, encode, and validate a batch of texts."""

        if isinstance(texts, str):
            raise ValueError("texts must be a list of strings, not a bare string")

        if not isinstance(texts, list):
            raise ValueError("texts must be a list of strings")

        if not texts:
            raise ValueError("texts must not be empty")

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"text at index {index} must be a string"
                )

            if not text.strip():
                raise ValueError(
                    f"text at index {index} must not be empty or whitespace-only"
                )

            stripped_text = text.lstrip()

            if stripped_text.startswith(("query: ", "passage: ")):
                raise ValueError(
                    f"text at index {index} is already prefixed"
                )

        prefixed_texts = [prefix + text for text in texts]

        # Count tokens with the tokenizer belonging to the loaded model.
        for index, text in enumerate(prefixed_texts):
            token_ids = self.model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]

            if len(token_ids) > self.config.max_seq_length:
                raise ValueError(
                    f"text at index {index} contains {len(token_ids)} tokens "
                    f"after prefixing; maximum allowed is "
                    f"{self.config.max_seq_length}"
                )

        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=self.config.batch_size,
            precision="float32",
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize_embeddings,
            device=self.config.device,
            show_progress_bar=False,
            output_value="sentence_embedding",
        )

        validate_embeddings(
            embeddings,
            self.config,
            expected_rows=len(texts),
        )

        return embeddings
