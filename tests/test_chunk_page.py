import pytest

from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.chunk_page import chunk_page
from multilingual_rag.ingestion.chunk_tokenizer import TokenizerAdapter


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


class IgnoreControlTokenizer(FakeFastTokenizer):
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
            if not character.isspace() and character != "\\x02":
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


def make_adapter(max_tokens=20, overlap_tokens=2):
    return TokenizerAdapter(
        FakeFastTokenizer(),
        ChunkConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ),
    )


def make_page(text, page_number=1):
    return {
        "page_number": page_number,
        "cleaned_text": text,
        "text": "This is deliberately different raw text.",
        "structure": {"blocks": []},
    }


def test_short_page_returns_one_chunk_with_provenance():
    text = "Hello world."
    chunks = chunk_page(
        make_page(text, page_number=3),
        "sample.pdf",
        make_adapter(),
    )

    assert len(chunks) == 1
    assert chunks[0] == {
        "source": "sample.pdf",
        "page_number": 3,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
        "token_count": 13,
    }


def test_chunking_uses_cleaned_text_not_raw_text_or_structure():
    chunks = chunk_page(
        make_page("Cleaned page text."),
        "sample.pdf",
        make_adapter(),
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Cleaned page text."


def test_empty_and_whitespace_only_pages_return_no_chunks():
    assert chunk_page(
        make_page(""),
        "sample.pdf",
        make_adapter(),
    ) == []

    assert chunk_page(
        make_page("  \n\t  "),
        "sample.pdf",
        make_adapter(),
    ) == []


def test_long_page_is_split_into_multiple_chunks():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_page(
        make_page(text, page_number=2),
        "sample.pdf",
        make_adapter(max_tokens=12, overlap_tokens=2),
    )

    assert len(chunks) > 1
    assert all(chunk["page_number"] == 2 for chunk in chunks)
    assert [chunk["chunk_index"] for chunk in chunks] == list(
        range(len(chunks))
    )
    assert all(chunk["token_count"] <= 12 for chunk in chunks)


def test_every_non_whitespace_character_is_preserved():
    text = "alpha beta gamma delta epsilon zeta eta theta"
    chunks = chunk_page(
        make_page(text),
        "sample.pdf",
        make_adapter(max_tokens=12, overlap_tokens=2),
    )

    covered = set()

    for chunk in chunks:
        covered.update(
            range(chunk["start_char"], chunk["end_char"])
        )

    for index, character in enumerate(text):
        if not character.isspace():
            assert index in covered


def test_chunk_offsets_reproduce_chunk_text():
    text = "alpha beta gamma delta epsilon"
    chunks = chunk_page(
        make_page(text),
        "sample.pdf",
        make_adapter(max_tokens=12, overlap_tokens=2),
    )

    for chunk in chunks:
        assert text[
            chunk["start_char"]:chunk["end_char"]
        ] == chunk["text"]


def test_unicode_and_bullet_characters_are_preserved():
    text = "Climate change affects ??????. \\uf0b7 Important point."
    chunks = chunk_page(
        make_page(text),
        "sample.pdf",
        make_adapter(max_tokens=20, overlap_tokens=2),
    )

    reconstructed_coverage = set()

    for chunk in chunks:
        reconstructed_coverage.update(
            range(chunk["start_char"], chunk["end_char"])
        )

    for index, character in enumerate(text):
        if not character.isspace():
            assert index in reconstructed_coverage


@pytest.mark.parametrize(
    "page, source, adapter",
    [
        (None, "sample.pdf", make_adapter()),
        ({"page_number": 1, "cleaned_text": "text"}, "", make_adapter()),
        ({"page_number": 1, "cleaned_text": "text"}, "sample.pdf", None),
        ({"cleaned_text": "text"}, "sample.pdf", make_adapter()),
        ({"page_number": 0, "cleaned_text": "text"}, "sample.pdf", make_adapter()),
        ({"page_number": 1, "cleaned_text": None}, "sample.pdf", make_adapter()),
    ],
)
def test_invalid_inputs_are_rejected(page, source, adapter):
    with pytest.raises(ValueError):
        chunk_page(page, source, adapter)


def test_missing_cleaned_text_is_rejected():
    with pytest.raises(ValueError, match="cleaned_text"):
        chunk_page(
            {"page_number": 1},
            "sample.pdf",
            make_adapter(),
        )


def test_tokenizer_ignored_control_characters_are_preserved():
    text = (
        "alpha beta gamma delta "
        + "\\x02"
        + " epsilon zeta eta theta iota kappa lambda"
    )

    adapter = TokenizerAdapter(
        IgnoreControlTokenizer(),
        ChunkConfig(max_tokens=12, overlap_tokens=2),
    )

    chunks = chunk_page(
        make_page(text),
        "sample.pdf",
        adapter,
    )

    assert len(chunks) > 1

    covered = set()

    for chunk in chunks:
        assert chunk["text"] == text[
            chunk["start_char"]:chunk["end_char"]
        ]
        assert chunk["token_count"] <= 12
        covered.update(range(chunk["start_char"], chunk["end_char"]))

    for index, character in enumerate(text):
        if not character.isspace():
            assert index in covered

    assert any("\\x02" in chunk["text"] for chunk in chunks)
