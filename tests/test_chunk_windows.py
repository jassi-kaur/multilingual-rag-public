import pytest

from multilingual_rag.ingestion.chunk_windows import (
    TokenWindow,
    chunk_token_windows,
)


def test_empty_offsets_return_no_windows():
    assert chunk_token_windows("", [], 10, 2) == []


def test_short_page_produces_one_window():
    windows = chunk_token_windows("Hi!", [(0, 3)], 10, 2)

    assert windows == [
        TokenWindow(
            token_start=0,
            token_end=1,
            start_char=0,
            end_char=3,
        )
    ]


def test_windows_use_end_exclusive_token_and_character_ranges():
    text = "one two three four five"
    offsets = [
        (0, 3),
        (4, 7),
        (8, 13),
        (14, 18),
        (19, 23),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=2,
        overlap_tokens=1,
        snap_to_whitespace=False,
    )

    assert windows == [
        TokenWindow(0, 2, 0, 7),
        TokenWindow(1, 3, 4, 13),
        TokenWindow(2, 4, 8, 18),
        TokenWindow(3, 5, 14, len(text)),
    ]


def test_whitespace_snapping_prefers_word_boundaries():
    text = "one two three four"
    offsets = [
        (0, 3),
        (4, 7),
        (8, 13),
        (14, 18),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=3,
        overlap_tokens=1,
        snap_to_whitespace=True,
    )

    assert windows == [
        TokenWindow(0, 3, 0, 13),
        TokenWindow(2, 4, 8, len(text)),
    ]


def test_long_word_uses_hard_token_boundary():
    text = "abcdefgh"
    offsets = [
        (0, 2),
        (2, 4),
        (4, 6),
        (6, 8),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=2,
        overlap_tokens=0,
        snap_to_whitespace=True,
    )

    assert windows == [
        TokenWindow(0, 2, 0, 4),
        TokenWindow(2, 4, 4, len(text)),
    ]


def test_windows_cover_all_non_whitespace_source_characters():
    text = "\uf0b7Alpha\nBeta"
    offsets = [
        (0, 1),
        (1, 6),
        (7, 11),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=2,
        overlap_tokens=1,
        snap_to_whitespace=False,
    )

    covered_positions = set()

    for window in windows:
        covered_positions.update(
            range(window.start_char, window.end_char)
        )

    for index, character in enumerate(text):
        if not character.isspace():
            assert index in covered_positions


def test_windows_are_deterministic():
    text = "one two three four five"
    offsets = [
        (0, 3),
        (4, 7),
        (8, 13),
        (14, 18),
        (19, 23),
    ]

    first = chunk_token_windows(text, offsets, 3, 1)
    second = chunk_token_windows(text, offsets, 3, 1)

    assert first == second


@pytest.mark.parametrize(
    ("text_token_budget", "overlap_tokens"),
    [
        (0, 0),
        (-1, 0),
        (5, -1),
        (5, 5),
        (5, 6),
    ],
)
def test_invalid_budget_and_overlap_are_rejected(
    text_token_budget,
    overlap_tokens,
):
    with pytest.raises(ValueError):
        chunk_token_windows(
            "hello",
            [(0, 5)],
            text_token_budget,
            overlap_tokens,
        )


@pytest.mark.parametrize(
    ("text", "offsets"),
    [
        ("hello", [(-1, 2)]),
        ("hello", [(0, 6)]),
        ("hello", [(2, 2)]),
        ("hello", [(3, 2)]),
        ("hello", [(1, 3), (0, 4)]),
        ("hello", [(0, 4), (1, 3)]),
    ],
)
def test_invalid_token_offsets_are_rejected(text, offsets):
    with pytest.raises(ValueError):
        chunk_token_windows(text, offsets, 5, 1)


def test_zero_overlap_is_supported():
    text = "one two three"
    offsets = [
        (0, 3),
        (4, 7),
        (8, 13),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=2,
        overlap_tokens=0,
        snap_to_whitespace=False,
    )

    assert [window.token_start for window in windows] == [0, 2]
    assert [window.token_end for window in windows] == [2, 3]


def test_overlapping_token_offsets_are_supported():
    text = "identification"
    offsets = [
        (0, 1),
        (0, 14),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=1,
        overlap_tokens=0,
        snap_to_whitespace=False,
    )

    assert windows == [
        TokenWindow(0, 1, 0, 1),
        TokenWindow(1, 2, 0, 14),
    ]


def test_duplicate_token_offsets_are_supported():
    text = "x"
    offsets = [
        (0, 1),
        (0, 1),
    ]

    windows = chunk_token_windows(
        text,
        offsets,
        text_token_budget=1,
        overlap_tokens=0,
        snap_to_whitespace=False,
    )

    assert windows == [
        TokenWindow(0, 1, 0, 1),
        TokenWindow(1, 2, 0, 1),
    ]
@pytest.mark.parametrize(
    ("text", "offsets", "budget", "overlap", "snap"),
    [
        (None, [], 10, 2, True),
        ("hello", None, 10, 2, True),
        ("hello", [], True, 2, True),
        ("hello", [], 10, True, True),
        ("hello", [], 10, 2, 1),
    ],
)
def test_invalid_window_input_types_are_rejected(
    text, offsets, budget, overlap, snap
):
    with pytest.raises(ValueError):
        chunk_token_windows(text, offsets, budget, overlap, snap)