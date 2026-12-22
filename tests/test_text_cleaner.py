from pathlib import Path

import pytest

from multilingual_rag.ingestion.text_cleaner import (
    CLEANING_PIPELINE_VERSION,
    CLEANING_POLICY_VERSION,
    clean_text,
    clean_text_with_audit,
)


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # Trailing spaces and tabs.
        ("Hello   \n", "Hello\n"),
        ("Hello\t\n", "Hello\n"),
        ("Hello \t  \n", "Hello\n"),
        ("Hello   ", "Hello"),
        ("A  \nB\t\n", "A\nB\n"),

        # Normalize CRLF, lone CR, and preserve LF.
        ("A  \r\nB\t\r\n", "A\nB\n"),
        ("A  \rB\t\r", "A\nB\n"),
        ("A  \nB\t\n", "A\nB\n"),
        ("a\r\nb", "a\nb"),
        ("a\rb", "a\nb"),
        ("a\nb", "a\nb"),
        ("\r\r\n", "\n\n"),
        ("\n\r", "\n\n"),
        ("A\r\n\r\nB  \r\n", "A\n\nB\n"),

        # Whitespace and formatting preservation.
        ("  Hello\n", "  Hello\n"),
        ("A   B\n", "A   B\n"),
        ("A\tB\n", "A\tB\n"),
        ("A\n\nB\n", "A\n\nB\n"),
        ("a\n\n\nb", "a\n\n\nb"),
        ("   \n", "\n"),
        ("col1\tcol2\t\n", "col1\tcol2\n"),
        ("Table | A  | B\t\r\n", "Table | A  | B\n"),
        ("- Item   \r\n- Next\t\r\n", "- Item\n- Next\n"),
        ("\u20b9 1,000.50!  \n", "\u20b9 1,000.50!\n"),

        # Unicode preservation.
        ("\u0928\u092e\u0938\u094d\u0924\u0947   \n", "\u0928\u092e\u0938\u094d\u0924\u0947\n"),
        ("caf\u00e9   \n", "caf\u00e9\n"),
        ("a\u00a0\n", "a\u00a0\n"),
        (
            "\u0928\u092e\u0938\u094d\u0924\u0947   \r\ncaf\u00e9\t\r",
            "\u0928\u092e\u0938\u094d\u0924\u0947\ncaf\u00e9\n",
        ),

        # Empty and newline-only input.
        ("", ""),
        ("\n", "\n"),
        ("\r\n\r\n", "\n\n"),

        # Out-of-scope line separators and control characters.
        ("a\u2028b", "a\u2028b"),
        ("a\u2029b", "a\u2029b"),
        ("a\x0bb", "a\x0bb"),
        ("a\x0cb", "a\x0cb"),
        ("a\x85b", "a\x85b"),
        ("a\x1cb", "a\x1cb"),
        ("a\x1db", "a\x1db"),
        ("a\x1eb", "a\x1eb"),
    ],
)
def test_clean_text(input_text, expected):
    assert clean_text(input_text) == expected


@pytest.mark.parametrize(
    "input_text",
    [
        "Hello   \n",
        "A  \r\nB\t\r\n",
        "A  \rB\t\r",
        "  Indented   text\t\n",
        "\u0928\u092e\u0938\u094d\u0924\u0947   \n",
        "caf\u00e9   \n",
        "A\tB\tC  \n",
        "a\r\nb",
        "\r\r\n",
        "\n\r",
        "a\u00a0\n",
        "a\u2028b",
        "a\u2029b",
        "a\x0bb",
        "a\x0cb",
        "a\x85b",
        "a\x1cb",
        "a\x1db",
        "a\x1eb",
        "a\n\n\nb",
        "   \n",
        "",
        "\n",
    ],
)
def test_clean_text_is_idempotent(input_text):
    once = clean_text(input_text)
    twice = clean_text(once)

    assert twice == once


def test_cleaning_pipeline_order():
    text = "A  \r\nB\t\r"

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    assert normalized == "A  \nB\t\n"

    expected = "A\nB\n"
    assert clean_text(text) == expected


def test_clean_text_preserves_table_spacing():
    text = "Table | A  | B\t\r\n"
    assert clean_text(text) == "Table | A  | B\n"


def test_clean_text_preserves_list_structure():
    text = "- Item   \r\n- Next\t\r\n"
    assert clean_text(text) == "- Item\n- Next\n"



def test_audited_cleaner_records_newline_normalization():
    result = clean_text_with_audit("A\r\nB\r")

    assert result["cleaned_text"] == "A\nB\n"

    rule = result["audit"]["rules"][0]
    assert rule["rule_id"] == "normalize_newlines"
    assert rule["changed"] is True
    assert rule["character_delta"] == -1


def test_audited_cleaner_records_trailing_whitespace_removal():
    result = clean_text_with_audit("A   \nB\t")

    assert result["cleaned_text"] == "A\nB"

    rule = result["audit"]["rules"][1]
    assert rule["rule_id"] == "remove_trailing_ascii_spaces_tabs"
    assert rule["changed"] is True
    assert rule["character_delta"] == -4


def test_audited_cleaner_records_unchanged_rules():
    result = clean_text_with_audit("A\nB")

    assert result["cleaned_text"] == "A\nB"

    for rule in result["audit"]["rules"]:
        assert rule["status"] == "applied"
        assert rule["changed"] is False
        assert rule["character_delta"] == 0


def test_audited_cleaner_records_pipeline_and_policy_versions():
    result = clean_text_with_audit("Test")

    policy_path = Path(__file__).parents[1] / "docs" / "stage4_cleaning_policy.md"
    policy_text = policy_path.read_text(encoding="utf-8")
    policy_version_line = next(
        line for line in policy_text.splitlines()
        if line.startswith("**Policy version:**")
    )
    documented_policy_version = policy_version_line.split(":", 1)[1].strip().strip("*").strip()

    assert result["audit"]["pipeline_version"] == CLEANING_PIPELINE_VERSION
    assert result["audit"]["policy_version"] == CLEANING_POLICY_VERSION
    assert CLEANING_PIPELINE_VERSION == "1.0.0"
    assert CLEANING_POLICY_VERSION == documented_policy_version


def test_audited_cleaner_records_overall_character_counts():
    original = "A  \r\nB\t"
    result = clean_text_with_audit(original)

    assert result["cleaned_text"] == "A\nB"
    assert result["audit"]["characters_before"] == len(original)
    assert result["audit"]["characters_after"] == len("A\nB")
    assert result["audit"]["character_delta"] == -4


def test_audited_cleaner_preserves_multilingual_content():
    original = "नमस्ते  \r\ncafé\t"
    result = clean_text_with_audit(original)

    assert result["cleaned_text"] == "नमस्ते\ncafé"
    assert result["audit"]["character_delta"] == -4


def test_audited_cleaner_matches_existing_cleaner():
    test_inputs = [
        "A  \r\nB\t\r",
        "  Indented text   \n",
        "नमस्ते   \r\ncafé\t",
        "",
        "\n\n",
        "Table | A  | B\t\n",
    ]

    for text in test_inputs:
        result = clean_text_with_audit(text)
        assert result["cleaned_text"] == clean_text(text)
