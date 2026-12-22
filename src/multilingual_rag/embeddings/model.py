
"""Verified, offline loading of the pinned multilingual E5 model."""

from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.integrity import EXPECTED_SNAPSHOT_FILES
from multilingual_rag.embeddings.snapshot_integrity import (
    verify_snapshot_integrity,
)


# Must match the nine approved entries in docs/e5_snapshot_integrity.json.
EXPECTED_SNAPSHOT_FILE_COUNT = len(EXPECTED_SNAPSHOT_FILES)

def _local_snapshot_path(
    config: E5Config,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return the expected pinned snapshot path in the local Hugging Face cache.

    This function constructs the expected path but does not check whether
    the directory exists. Callers can use the returned path to implement
    their own missing-snapshot handling.
    """

    if not isinstance(config, E5Config):
        raise ValueError("config must be an E5Config instance")

    cache_root = Path(HF_HUB_CACHE if cache_dir is None else cache_dir)
    model_cache_name = f"models--{config.model_name.replace('/', '--')}"

    snapshot_path = (
        cache_root
        / model_cache_name
        / "snapshots"
        / config.revision
    )

    return snapshot_path


def load_e5_model(
    config: E5Config,
    snapshot_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
):
    """Load the verified pinned E5 model from an exact local snapshot.

    Integrity verification completes before importing model dependencies
    or constructing the model. No model download is permitted.

    Raises:
        ValueError: If the configuration or snapshot identity is invalid.
        FileNotFoundError: If the local snapshot directory is unavailable.
        RuntimeError: If integrity verification fails or the integrity
            manifest is missing or unreadable, or if model checks fail.
    """

    if not isinstance(config, E5Config):
        raise ValueError("config must be an E5Config instance")

    if snapshot_dir is None:
        verified_snapshot_dir = _local_snapshot_path(config)
    else:
        verified_snapshot_dir = Path(snapshot_dir)

    if verified_snapshot_dir.name != config.revision:
        raise ValueError(
            "Snapshot directory name does not match config.revision"
        )

    if not verified_snapshot_dir.is_dir():
        raise FileNotFoundError(
            "Pinned E5 snapshot is not available locally: "
            f"{verified_snapshot_dir}"
        )

    # This default path assumes a source checkout or editable installation.
    if manifest_path is None:
        project_root = Path(__file__).resolve().parents[3]
        manifest_path = (
            project_root / "docs" / "e5_snapshot_integrity.json"
        )

    # Verify the snapshot before importing or constructing the model.
    try:
        integrity_result = verify_snapshot_integrity(
            verified_snapshot_dir,
            manifest_path,
        )
    except Exception as exc:
        raise RuntimeError(
            "Pinned E5 snapshot integrity verification raised an error"
        ) from exc

    # The verifier returns numeric counts, not a Boolean passed value.
    if not isinstance(integrity_result, dict):
        raise RuntimeError(
            "Pinned E5 snapshot integrity verification failed: "
            "verifier returned an invalid result"
        )

    if (
        type(integrity_result.get("files_checked")) is not int
        or integrity_result["files_checked"] != EXPECTED_SNAPSHOT_FILE_COUNT
        or type(integrity_result.get("passed")) is not int
        or integrity_result["passed"] != EXPECTED_SNAPSHOT_FILE_COUNT
        or type(integrity_result.get("failed")) is not int
        or integrity_result["failed"] != 0
        or integrity_result.get("failures") != []
        or integrity_result.get("model_name") != config.model_name
        or integrity_result.get("revision") != config.revision
        or integrity_result.get("algorithm") != "sha256"
    ):
        raise RuntimeError(
            "Pinned E5 snapshot integrity verification failed"
        )

    # Heavy dependencies are imported only after integrity verification.
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(verified_snapshot_dir),
        device=config.device,
        local_files_only=True,
        trust_remote_code=False,
    )

    # Verify that all model parameters use float32.
    parameters = list(model.parameters())

    if not parameters:
        raise RuntimeError(
            "Loaded E5 model has no parameters to validate"
        )

    if any(parameter.dtype != torch.float32 for parameter in parameters):
        raise RuntimeError(
            "Loaded E5 model parameters must all have dtype torch.float32"
        )

    # Set and verify the configured sequence length.
    model.max_seq_length = config.max_seq_length

    if model.max_seq_length != config.max_seq_length:
        raise RuntimeError(
            "Loaded model max_seq_length does not match E5Config"
        )

    # Validate the embedding dimension using the current API.
    embedding_dimension = model.get_embedding_dimension()

    if embedding_dimension is None:
        raise RuntimeError(
            "Loaded model did not report an embedding dimension"
        )

    if embedding_dimension != config.embedding_dimension:
        raise RuntimeError(
            "Loaded model embedding dimension does not match E5Config"
        )

    return model
