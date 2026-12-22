
"""Shared integrity and reproducibility helpers for embedding artifacts."""

import hashlib
import json
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from multilingual_rag.embeddings.config import E5Config


CHUNK_ID_HASH_METHOD = (
    "sha256_utf8_ids_joined_by_lf_without_trailing_newline"
)

EXPECTED_SNAPSHOT_FILES = frozenset(
    {
        "config.json",
        "model.safetensors",
        "modules.json",
        "sentencepiece.bpe.model",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "1_Pooling/config.json",
    }
)

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def validate_sha256(value: object, field_name: str) -> str:
    """Validate and return a lowercase, 64-character SHA-256 digest."""

    if (
        not isinstance(value, str)
        or SHA256_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(
            f"{field_name} must be exactly 64 lowercase hexadecimal characters"
        )

    return value


def sha256_file(path: str | Path) -> str:
    """Calculate a file's SHA-256 digest without loading it all into memory."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Cannot calculate SHA-256; file does not exist: {file_path}"
        )

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def sha256_chunk_ids(chunk_ids: list[str]) -> str:
    """Hash ordered chunk IDs joined by LF without a trailing LF."""

    if not isinstance(chunk_ids, list):
        raise ValueError("chunk_ids must be a list")

    if any(not isinstance(chunk_id, str) for chunk_id in chunk_ids):
        raise ValueError("Every chunk ID must be a string")

    payload = "\n".join(chunk_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_snapshot_integrity_record(
    manifest_path: str | Path,
    config: E5Config,
) -> dict[str, Any]:
    """Load and strictly validate the approved nine-file E5 snapshot record."""

    if not isinstance(config, E5Config):
        raise ValueError("config must be an E5Config instance")

    path = Path(manifest_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Snapshot integrity record does not exist: {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            "Snapshot integrity record is not valid UTF-8 JSON"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "Snapshot integrity record must be a JSON object"
        )

    expected_top_level_keys = {
        "model_name",
        "revision",
        "algorithm",
        "files",
    }

    if set(data) != expected_top_level_keys:
        raise ValueError(
            "Snapshot integrity record contains missing or unexpected keys"
        )

    if data["model_name"] != config.model_name:
        raise ValueError(
            "Snapshot integrity record model_name does not match E5Config"
        )

    if data["revision"] != config.revision:
        raise ValueError(
            "Snapshot integrity record revision does not match E5Config"
        )

    if data["algorithm"] != "sha256":
        raise ValueError(
            "Snapshot integrity record must use SHA-256"
        )

    files = data["files"]

    if not isinstance(files, dict):
        raise ValueError(
            "Snapshot integrity record must contain exactly nine approved files"
        )

    if set(files) != EXPECTED_SNAPSHOT_FILES:
        raise ValueError(
            "Snapshot integrity record must contain exactly the nine approved files"
        )

    snapshot_files: list[dict[str, Any]] = []

    for filename in sorted(EXPECTED_SNAPSHOT_FILES):
        record = files[filename]

        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid snapshot integrity entry for {filename}"
            )

        if set(record) != {"size", "sha256"}:
            raise ValueError(
                f"Snapshot integrity entry has missing or unexpected keys: {filename}"
            )

        size = record["size"]

        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            raise ValueError(
                f"Invalid nonnegative file size for {filename}"
            )

        digest = validate_sha256(
            record["sha256"],
            f"Snapshot SHA-256 for {filename}",
        )

        snapshot_files.append(
            {
                "name": filename,
                "size": size,
                "sha256": digest,
            }
        )

    model_record = files["model.safetensors"]

    return {
        "files": snapshot_files,
        "model_safetensors_sha256": model_record["sha256"],
    }


def environment_versions() -> dict[str, str]:
    """Return actual runtime versions used by embedding generation."""

    package_names = {
        "numpy": "numpy",
        "sentence_transformers": "sentence-transformers",
        "torch": "torch",
        "transformers": "transformers",
    }

    versions = {
        "python": sys.version.split()[0],
    }

    for key, package_name in package_names.items():
        try:
            versions[key] = version(package_name)
        except PackageNotFoundError as exc:
            raise RuntimeError(
                f"Required package version is unavailable: {package_name}"
            ) from exc

    return versions
