
import numpy as np
import pytest
from types import SimpleNamespace
from multilingual_rag.embeddings.config import E5Config

import multilingual_rag.embeddings.encode_public_corpus as public_encoder


class FakeEncoder:
    def __init__(self, embeddings):
        self.config = E5Config()
        self.embeddings = embeddings
        self.calls = []

    def encode_passages(self, texts):
        self.calls.append(list(texts))
        return self.embeddings


def _valid_embeddings(row_count):
    embeddings = np.zeros((row_count, 384), dtype=np.float32)

    for index in range(row_count):
        embeddings[index, index] = 1.0

    return embeddings


def _make_chunk(text):
    return SimpleNamespace(text=text)


def test_rejects_empty_public_chunks_without_calling_encoder():
    encoder = FakeEncoder(_valid_embeddings(1))

    with pytest.raises(
        ValueError,
        match="empty public corpus",
    ):
        public_encoder.encode_public_corpus([], encoder)

    assert encoder.calls == []


def test_encodes_selected_public_texts_in_original_order():
    chunks = [
        _make_chunk("Synthetic public passage one."),
        _make_chunk("Synthetic public passage two."),
    ]
    embeddings = _valid_embeddings(2)
    encoder = FakeEncoder(embeddings)

    result = public_encoder.encode_public_corpus(
        chunks,
        encoder,
    )

    assert encoder.calls == [[
        "Synthetic public passage one.",
        "Synthetic public passage two.",
    ]]
    np.testing.assert_array_equal(result, embeddings)


def test_rejects_invalid_encoder_output():
    chunks = [
        _make_chunk("Synthetic public passage."),
    ]

    invalid_embeddings = np.zeros(
        (1, 384),
        dtype=np.float32,
    )
    encoder = FakeEncoder(invalid_embeddings)

    with pytest.raises(ValueError, match="L2 norm"):
        public_encoder.encode_public_corpus(
            chunks,
            encoder,
        )

    assert len(encoder.calls) == 1
