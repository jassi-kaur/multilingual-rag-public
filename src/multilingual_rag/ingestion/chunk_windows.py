"""Pure token-offset windowing utilities for page-level chunking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenWindow:
    """A token window and its corresponding source character span."""

    token_start: int
    token_end: int
    start_char: int
    end_char: int


def _starts_after_whitespace(text: str, char_index: int) -> bool:
    """Return whether a character position starts a whitespace-delimited word."""
    return char_index == 0 or text[char_index - 1].isspace()


def chunk_token_windows(
    text: str,
    offsets: list[tuple[int, int]],
    text_token_budget: int,
    overlap_tokens: int,
    snap_to_whitespace: bool = True,
) -> list[TokenWindow]:
    """Create deterministic windows from tokenizer character offsets.

    Token and character ranges are zero-based and end-exclusive.
    Offsets must come from tokenization without special tokens or a prefix.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")

    if not isinstance(offsets, list):
        raise ValueError("offsets must be a list")

    if (
        not isinstance(text_token_budget, int)
        or isinstance(text_token_budget, bool)
    ):
        raise ValueError("text_token_budget must be an integer")

    if (
        not isinstance(overlap_tokens, int)
        or isinstance(overlap_tokens, bool)
    ):
        raise ValueError("overlap_tokens must be an integer")

    if not isinstance(snap_to_whitespace, bool):
        raise ValueError("snap_to_whitespace must be a boolean")

    if text_token_budget <= 0:
        raise ValueError("text_token_budget must be positive")

    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative")

    if overlap_tokens >= text_token_budget:
        raise ValueError("overlap_tokens must be smaller than text_token_budget")

    if not offsets:
        return []

    previous_start = -1
    previous_end = -1

    for start, end in offsets:
        if start < 0 or end <= start or end > len(text):
            raise ValueError("Invalid token offset")

        if start < previous_start:
            raise ValueError("Token start offsets must be non-decreasing")

        if end < previous_end:
            raise ValueError("Token end offsets must be non-decreasing")

        previous_start = start
        previous_end = end

    windows = []
    token_count = len(offsets)
    token_start = 0

    while token_start < token_count:
        proposed_end = min(token_start + text_token_budget, token_count)
        token_end = proposed_end

        # Prefer ending immediately before the next whitespace-delimited word.
        if snap_to_whitespace and proposed_end < token_count:
            candidate_end = proposed_end

            while candidate_end > token_start:
                next_token_start = offsets[candidate_end][0]

                if _starts_after_whitespace(text, next_token_start):
                    break

                candidate_end -= 1

            # If no word boundary exists, retain the hard token limit.
            if candidate_end > token_start:
                token_end = candidate_end

        start_char = offsets[token_start][0]
        end_char = offsets[token_end - 1][1]

        if token_start == 0:
            start_char = 0

        if token_end == token_count:
            end_char = len(text)

        windows.append(
            TokenWindow(
                token_start=token_start,
                token_end=token_end,
                start_char=start_char,
                end_char=end_char,
            )
        )

        if token_end == token_count:
            break

        # Aim for the configured overlap.
        desired_start = max(token_start + 1, token_end - overlap_tokens)
        next_start = desired_start

        if snap_to_whitespace:
            # Move forward to a word boundary, but never skip tokens.
            while (
                next_start < token_end
                and not _starts_after_whitespace(text, offsets[next_start][0])
            ):
                next_start += 1

        # If no boundary exists within the previous window, use its end.
        # This creates a hard cut rather than losing token coverage.
        if next_start > token_end:
            next_start = token_end

        token_start = max(token_start + 1, next_start)

    # Bridge source-character gaps between adjacent token windows.
    # Some tokenizers do not assign offsets to every source character.
    for index in range(1, len(windows)):
        previous = windows[index - 1]
        current = windows[index]

        if current.start_char > previous.end_char:
            windows[index] = TokenWindow(
                token_start=current.token_start,
                token_end=current.token_end,
                start_char=previous.end_char,
                end_char=current.end_char,
            )

    return windows
