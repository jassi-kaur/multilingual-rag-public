import pytest

from multilingual_rag.ingestion.chunk_config import (
    CHUNKER_VERSION,
    MODEL_MAX_SEQUENCE_LENGTH,
    ChunkConfig,
)


def test_default_configuration():
    config = ChunkConfig()

    assert config.tokenizer_name == "intfloat/multilingual-e5-small"
    assert config.max_tokens == 450
    assert config.overlap_tokens == 50
    assert config.prefix == "passage: "
    assert config.snap_to_whitespace is True
    assert CHUNKER_VERSION == "0.1"
    assert MODEL_MAX_SEQUENCE_LENGTH == 512


def test_configuration_is_immutable():
    config = ChunkConfig()

    with pytest.raises(AttributeError):
        config.max_tokens = 400


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tokenizer_name": ""},
        {"tokenizer_name": "   "},
        {"tokenizer_name": None},
        {"max_tokens": 0},
        {"max_tokens": -1},
        {"max_tokens": 513},
        {"max_tokens": True},
        {"max_tokens": 450.5},
        {"overlap_tokens": -1},
        {"overlap_tokens": True},
        {"overlap_tokens": 10.5},
        {"prefix": None},
        {"snap_to_whitespace": 1},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ChunkConfig(**kwargs)


def test_custom_valid_configuration():
    config = ChunkConfig(
        max_tokens=400,
        overlap_tokens=40,
        prefix="passage:",
        snap_to_whitespace=False,
    )

    assert config.max_tokens == 400
    assert config.overlap_tokens == 40
    assert config.prefix == "passage:"
    assert config.snap_to_whitespace is False


def test_valid_text_token_budget():
    config = ChunkConfig(overlap_tokens=50)

    config.validate_text_token_budget(446)


@pytest.mark.parametrize("budget", [0, -1, 50, True, 446.5, None])
def test_invalid_text_token_budget_is_rejected(budget):
    config = ChunkConfig(overlap_tokens=50)

    with pytest.raises(ValueError):
        config.validate_text_token_budget(budget)
