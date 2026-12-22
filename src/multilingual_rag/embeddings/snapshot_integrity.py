"""Local verification of pinned E5 model and tokenizer snapshot files."""

import hashlib
import json
import re
from pathlib import Path

from multilingual_rag.embeddings import E5Config
from multilingual_rag.embeddings.integrity import EXPECTED_SNAPSHOT_FILES


def verify_snapshot_integrity(
    snapshot_dir: str | Path,
    manifest_path: str | Path,
) -> dict:
    """Verify local snapshot file sizes and SHA-256 hashes."""

    snapshot_dir = Path(snapshot_dir)
    manifest_path = Path(manifest_path)

    if not snapshot_dir.is_dir():
        raise FileNotFoundError("Snapshot directory does not exist")

    if not manifest_path.is_file():
        raise FileNotFoundError("Snapshot integrity manifest does not exist")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Snapshot integrity manifest is not valid UTF-8 JSON") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must contain a JSON object")

    config = E5Config()

    if manifest.get("model_name") != config.model_name:
        raise ValueError("Manifest model_name does not match E5 configuration")

    if manifest.get("revision") != config.revision:
        raise ValueError("Manifest revision does not match E5 configuration")

    if manifest.get("algorithm") != "sha256":
        raise ValueError("Only SHA-256 manifests are supported")

    files = manifest.get("files")

    expected_filenames = EXPECTED_SNAPSHOT_FILES

    if not isinstance(files, dict):
        raise ValueError("Manifest must contain exactly the nine approved files")

    for filename in files:
        if not isinstance(filename, str) or filename not in expected_filenames:
            raise ValueError("Manifest contains an invalid filename")

    if set(files) != expected_filenames:
        raise ValueError("Manifest must contain exactly the nine approved files")

    failures = []
    checked = 0

    for filename, expected in files.items():

        if not isinstance(expected, dict):
            raise ValueError(f"Invalid manifest entry for {filename}")

        expected_size = expected.get("size")
        expected_hash = expected.get("sha256")

        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size <= 0
        ):
            raise ValueError(f"Invalid expected size for {filename}")

        if (
            not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
        ):
            raise ValueError(f"Invalid SHA-256 value for {filename}")

        file_path = snapshot_dir / filename
        checked += 1
        issues = []

        try:
            resolved_path = file_path.resolve(strict=True)
        except (OSError, RuntimeError):
            issues.append("file_missing")
        else:
            if not resolved_path.is_file():
                issues.append("file_missing")
            else:
                actual_size = resolved_path.stat().st_size

                if actual_size != expected_size:
                    issues.append("size_mismatch")

                digest = hashlib.sha256()

                with resolved_path.open("rb") as file:
                    for block in iter(
                        lambda: file.read(1024 * 1024),
                        b"",
                    ):
                        digest.update(block)

                if digest.hexdigest() != expected_hash:
                    issues.append("sha256_mismatch")

        if issues:
            failures.append(
                {
                    "file": filename,
                    "issues": issues,
                }
            )

    return {
        "files_checked": checked,
        "passed": checked - len(failures),
        "failed": len(failures),
        "failures": failures,
        "algorithm": "sha256",
        "model_name": config.model_name,
        "revision": config.revision,
    }
