
import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from multilingual_rag.embeddings import E5Config
from multilingual_rag.embeddings.model import _local_snapshot_path


def _skip_if_snapshot_unavailable(config, cache_dir=None):
    snapshot_path = _local_snapshot_path(config, cache_dir)

    if (
        not snapshot_path.is_dir()
        or not (snapshot_path / "modules.json").is_file()
    ):
        pytest.skip(
            f"Pinned E5 snapshot is not available locally: {snapshot_path}"
        )

    return snapshot_path


def test_missing_pinned_snapshot_is_skipped(tmp_path):
    config = E5Config()

    with pytest.raises(pytest.skip.Exception):
        _skip_if_snapshot_unavailable(config, cache_dir=tmp_path)


def test_available_pinned_snapshot_is_not_skipped(tmp_path):
    config = E5Config()
    snapshot_path = _local_snapshot_path(config, tmp_path)
    snapshot_path.mkdir(parents=True)
    (snapshot_path / "modules.json").write_text("[]", encoding="utf-8")

    assert _skip_if_snapshot_unavailable(
        config,
        cache_dir=tmp_path,
    ) == snapshot_path


@pytest.mark.slow
def test_e5_model_smoke():
    config = E5Config()

    # Skip before model loading if the exact pinned snapshot is unavailable.
    _skip_if_snapshot_unavailable(config)

    model = SentenceTransformer(
        config.model_name,
        revision=config.revision,
        device=config.device,
        local_files_only=config.local_files_only,
    )

    model.max_seq_length = config.max_seq_length

    queries = [
        config.query_prefix
        + "\u091c\u0932\u0935\u093e\u092f\u0941 \u092a\u0930\u093f\u0935\u0930\u094d\u0924\u0928 \u0915\u093e \u0915\u094d\u092f\u093e \u092a\u094d\u0930\u092d\u093e\u0935 \u0939\u0948?"
    ]

    passages = [
        config.passage_prefix
        + "Climate change affects global temperatures and weather patterns."
    ]

    query_embeddings = model.encode(
        queries,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
    )

    passage_embeddings = model.encode(
        passages,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
    )

    assert model.max_seq_length == config.max_seq_length

    assert query_embeddings.shape == (1, config.embedding_dimension)
    assert passage_embeddings.shape == (1, config.embedding_dimension)

    assert np.isfinite(query_embeddings).all()
    assert np.isfinite(passage_embeddings).all()

    similarity = np.dot(query_embeddings[0], passage_embeddings[0])

    assert np.isfinite(similarity)
    assert -1.0 <= similarity <= 1.0

    print(f"\nCross-lingual similarity: {similarity:.4f}")