from dataclasses import FrozenInstanceError

import pytest

from multilingual_rag.embeddings import E5Config
from multilingual_rag.ingestion.chunk_config import ChunkConfig


APPROVED_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def test_default_configuration_matches_approved_constants():
    config = E5Config()

    assert config.model_name == "intfloat/multilingual-e5-small"
    assert config.revision == APPROVED_REVISION
    assert config.embedding_dimension == 384
    assert config.max_seq_length == 512
    assert config.device == "cpu"
    assert config.dtype == "float32"
    assert config.query_prefix == "query: "
    assert config.passage_prefix == "passage: "
    assert config.normalize_embeddings is True
    assert config.local_files_only is True
    assert config.batch_size == 16


def test_prefixes_include_trailing_spaces():
    config = E5Config()

    assert config.query_prefix.endswith(" ")
    assert config.passage_prefix.endswith(" ")
    assert config.query_prefix == "query: "
    assert config.passage_prefix == "passage: "


def test_configuration_is_immutable():
    config = E5Config()

    with pytest.raises(FrozenInstanceError):
        config.batch_size = 32


def test_passage_prefix_matches_chunk_config():
    e5_config = E5Config()
    chunk_config = ChunkConfig()

    assert e5_config.passage_prefix == chunk_config.prefix


def test_chunk_token_budget_does_not_exceed_model_limit():
    e5_config = E5Config()
    chunk_config = ChunkConfig()

    assert chunk_config.max_tokens <= e5_config.max_seq_length


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": "another/model"},
        {"model_name": ""},
        {"revision": "614241f"},
        {"revision": "614241F622F53C4EEFF9890BDC4F31CFECC418B3"},
        {"revision": "g14241f622f53c4eeff9890bdc4f31cfecc418b3"},
        {"revision": "614241f622f53c4eeff9890bdc4f31cfecc418b33"},
        {"embedding_dimension": 0},
        {"embedding_dimension": 128},
        {"embedding_dimension": True},
        {"embedding_dimension": False},
        {"embedding_dimension": 384.0},
        {"max_seq_length": 256},
        {"max_seq_length": True},
        {"max_seq_length": 512.0},
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 16.0},
        {"device": "cuda"},
        {"dtype": "float16"},
        {"query_prefix": "query:"},
        {"passage_prefix": "passage:"},
        {"normalize_embeddings": False},
        {"normalize_embeddings": 1},
        {"local_files_only": False},
        {"local_files_only": 1},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        E5Config(**kwargs)


@pytest.mark.parametrize(
    "field",
    [
        "model_name",
        "revision",
        "device",
        "dtype",
        "query_prefix",
        "passage_prefix",
    ],
)
@pytest.mark.parametrize("value", [None, 123, True])
def test_non_string_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        E5Config(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "normalize_embeddings",
        "local_files_only",
    ],
)
@pytest.mark.parametrize("value", [None, 0, 1, "True"])
def test_non_boolean_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        E5Config(**{field: value})
