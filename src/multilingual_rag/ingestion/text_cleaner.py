import re

CLEANING_PIPELINE_VERSION = "1.0.0"
CLEANING_POLICY_VERSION = "0.9"


def clean_text(text: str) -> str:
    """Normalize line endings and remove trailing ASCII spaces and tabs."""
    text = re.sub(r"\r\n|\r", "\n", text)
    return re.sub(r"[ \t]+(?=\n|$)", "", text)


def clean_text_with_audit(text: str) -> dict:
    """Clean text and return a per-rule audit record."""

    original_text = text
    rules = []

    # Rule 1: Normalize CRLF and lone CR to LF.
    normalized_text = re.sub(r"\r\n|\r", "\n", text)

    rules.append({
        "rule_id": "normalize_newlines",
        "status": "applied",
        "changed": normalized_text != text,
        "characters_before": len(text),
        "characters_after": len(normalized_text),
        "character_delta": len(normalized_text) - len(text),
    })

    # Rule 2: Remove trailing ASCII spaces and tabs.
    cleaned_text = re.sub(
        r"[ \t]+(?=\n|$)",
        "",
        normalized_text,
    )

    rules.append({
        "rule_id": "remove_trailing_ascii_spaces_tabs",
        "status": "applied",
        "changed": cleaned_text != normalized_text,
        "characters_before": len(normalized_text),
        "characters_after": len(cleaned_text),
        "character_delta": len(cleaned_text) - len(normalized_text),
    })

    return {
        "cleaned_text": cleaned_text,
        "audit": {
            "pipeline_version": CLEANING_PIPELINE_VERSION,
            "policy_version": CLEANING_POLICY_VERSION,
            "characters_before": len(original_text),
            "characters_after": len(cleaned_text),
            "character_delta": len(cleaned_text) - len(original_text),
            "rules": rules,
        },
    }
