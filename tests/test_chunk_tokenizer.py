import pytest

from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.chunk_tokenizer import (
    TokenizerAdapter,
    TokenizedText,
)


class FakeFastTokenizer:
    is_fast = True
    model_max_length = 512

    def __call__(
        self,
        text,
        add_special_tokens=True,
        return_offsets_mapping=False,
        truncation=False,
    ):
        prefix = "passage: "
        tokens = []
        offsets = []

        if text.startswith(prefix):
            text_offset = len(prefix)
            body = text[text_offset:]
        else:
            text_offset = 0
            body = text

        for index, character in enumerate(body):
            if not character.isspace():
                tokens.append(ord(character))
                offsets.append(
                    (text_offset + index, text_offset + index + 1)
                )

        if add_special_tokens:
            tokens = [0] + tokens + [2]

            if return_offsets_mapping:
                offsets = [(0, 0)] + offsets + [(0, 0)]

        result = {"input_ids": tokens}

        if return_offsets_mapping:
            result["offset_mapping"] = offsets

        return result


def test_adapter_calculates_prefix_and_special_token_overhead():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )

    assert adapter.prefix_overhead == 2
    assert adapter.text_token_budget == 18


def test_tokenize_text_returns_original_text_offsets():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )

    result = adapter.tokenize_text("Hi there")

    assert isinstance(result, TokenizedText)
    assert result.input_ids == (ord("H"), ord("i"), ord("t"),
                                ord("h"), ord("e"), ord("r"), ord("e"))
    assert result.offsets == (
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
    )


def test_total_token_count_includes_prefix_and_special_tokens():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )

    assert adapter.count_total_tokens("Hi") == 4


def test_fits_model_input_checks_configured_limit():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=6, overlap_tokens=2),
    )

    assert adapter.fits_model_input("Hi")
    assert not adapter.fits_model_input("Hello")


def test_empty_text_has_only_prefix_and_special_tokens():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )

    assert adapter.tokenize_text("").input_ids == ()
    assert adapter.count_total_tokens("") == 2


def test_non_string_text_is_rejected():
    adapter = TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(max_tokens=20, overlap_tokens=2),
    )

    with pytest.raises(ValueError):
        adapter.tokenize_text(None)

    with pytest.raises(ValueError):
        adapter.count_total_tokens(None)


def test_none_tokenizer_is_rejected():
    with pytest.raises(ValueError):
        TokenizerAdapter(None, ChunkConfig())


def test_slow_tokenizer_is_rejected():
    class SlowTokenizer:
        is_fast = False

    with pytest.raises(ValueError):
        TokenizerAdapter(SlowTokenizer(), ChunkConfig())


def test_tokenizer_max_length_is_enforced():
    class ShortTokenizer(FakeFastTokenizer):
        model_max_length = 128

    with pytest.raises(ValueError):
        TokenizerAdapter(
            ShortTokenizer(),
            ChunkConfig(max_tokens=200, overlap_tokens=10),
        )


def test_overlap_must_fit_calculated_text_budget():
    with pytest.raises(ValueError):
        TokenizerAdapter(
            FakeFastTokenizer(),
            ChunkConfig(max_tokens=5, overlap_tokens=4),
        )
def test_invalid_configuration_object_is_rejected():
    with pytest.raises(ValueError, match="config must be a ChunkConfig"):
        TokenizerAdapter(FakeFastTokenizer(), None)