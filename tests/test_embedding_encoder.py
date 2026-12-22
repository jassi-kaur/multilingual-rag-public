
import numpy as np
import pytest

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings import encoder as encoder_module


class FakeTokenizer:
    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
    ):
        tokens = text.split()

        if add_special_tokens:
            tokens = ["<s>"] + tokens + ["</s>"]

        return {"input_ids": list(range(len(tokens)))}


class FakeModel:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.calls = []

    def encode(
        self,
        texts,
        batch_size,
        precision,
        convert_to_numpy,
        normalize_embeddings,
        device,
        show_progress_bar,
        output_value,
    ):
        self.calls.append(
            {
                "texts": list(texts),
                "batch_size": batch_size,
                "precision": precision,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "device": device,
                "show_progress_bar": show_progress_bar,
                "output_value": output_value,
            }
        )

        embeddings = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        for index in range(len(texts)):
            embeddings[index, index % 384] = 1.0

        return embeddings


@pytest.fixture
def config():
    return E5Config()


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def encoder(monkeypatch, config, fake_model):
    monkeypatch.setattr(
        encoder_module,
        "load_e5_model",
        lambda supplied_config: fake_model,
    )

    return encoder_module.E5Encoder(config)


def test_constructor_rejects_invalid_config():
    with pytest.raises(ValueError, match="E5Config"):
        encoder_module.E5Encoder("invalid")


def test_constructor_loads_model_with_supplied_config(
    monkeypatch,
    config,
    fake_model,
):
    calls = []

    def fake_loader(supplied_config):
        calls.append(supplied_config)
        return fake_model

    monkeypatch.setattr(
        encoder_module,
        "load_e5_model",
        fake_loader,
    )

    result = encoder_module.E5Encoder(config)

    assert result.config is config
    assert result.model is fake_model
    assert calls == [config]


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
def test_encoder_rejects_bare_string(encoder, method_name):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="bare string"):
        method("This is not a list")


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
def test_encoder_rejects_non_list(encoder, method_name):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="list"):
        method(("first", "second"))


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
def test_encoder_rejects_empty_list(encoder, method_name):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="must not be empty"):
        method([])


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\t",
        "\n",
    ],
)
def test_encoder_rejects_blank_text(encoder, method_name, text):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="whitespace-only"):
        method([text])


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
def test_encoder_rejects_non_string_list_items(
    encoder,
    method_name,
):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="must be a string"):
        method(["valid text", 123])


@pytest.mark.parametrize(
    "method_name",
    ["encode_queries", "encode_passages"],
)
@pytest.mark.parametrize(
    "text",
    [
        "query: already prefixed text",
        "passage: already prefixed text",
        "   query: already prefixed text",
        "   passage: already prefixed text",
    ],
)
def test_encoder_rejects_already_prefixed_text(
    encoder,
    method_name,
    text,
):
    method = getattr(encoder, method_name)

    with pytest.raises(ValueError, match="already prefixed"):
        method([text])


def test_query_encoding_adds_query_prefix(encoder, fake_model):
    result = encoder.encode_queries(["What is climate change?"])

    assert result.shape == (1, 384)
    assert result.dtype == np.float32

    call = fake_model.calls[0]
    assert call["texts"] == ["query: What is climate change?"]


def test_passage_encoding_adds_passage_prefix(encoder, fake_model):
    result = encoder.encode_passages(
        ["Climate change affects global temperatures."]
    )

    assert result.shape == (1, 384)
    assert result.dtype == np.float32

    call = fake_model.calls[0]
    assert call["texts"] == [
        "passage: Climate change affects global temperatures."
    ]


def test_encoder_uses_configured_model_encode_settings(
    encoder,
    fake_model,
    config,
):
    encoder.encode_queries(["A synthetic query"])

    call = fake_model.calls[0]

    assert call == {
        "texts": ["query: A synthetic query"],
        "batch_size": config.batch_size,
        "precision": "float32",
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "device": "cpu",
        "show_progress_bar": False,
        "output_value": "sentence_embedding",
    }


def test_encoder_rejects_text_exceeding_model_token_limit(
    encoder,
):
    # Prefix plus special tokens makes this longer than 512 tokens.
    long_text = "word " * 512

    with pytest.raises(ValueError, match="maximum allowed"):
        encoder.encode_queries([long_text])


def test_encoder_preserves_order_across_batch_boundary(
    encoder,
    fake_model,
):
    texts = [f"Synthetic passage number {index}" for index in range(20)]

    embeddings = encoder.encode_passages(texts)

    assert embeddings.shape == (20, 384)
    assert embeddings.dtype == np.float32
    assert len(fake_model.calls) == 1

    encoded_texts = fake_model.calls[0]["texts"]

    assert encoded_texts == [
        f"passage: {text}" for text in texts
    ]

    # Each row's one-hot position records its original input position.
    assert np.argmax(embeddings, axis=1).tolist() == list(range(20))


def test_encoder_validates_returned_embedding_shape(
    monkeypatch,
    config,
):
    class InvalidShapeModel(FakeModel):
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 10), dtype=np.float32)

    invalid_model = InvalidShapeModel()

    monkeypatch.setattr(
        encoder_module,
        "load_e5_model",
        lambda supplied_config: invalid_model,
    )

    result = encoder_module.E5Encoder(config)

    with pytest.raises(ValueError, match="dimensions"):
        result.encode_queries(["A synthetic query"])


def test_encoder_validates_returned_embedding_dtype(
    monkeypatch,
    config,
):
    class InvalidDtypeModel(FakeModel):
        def encode(self, texts, **kwargs):
            embeddings = np.zeros((len(texts), 384), dtype=np.float64)
            embeddings[:, 0] = 1.0
            return embeddings

    invalid_model = InvalidDtypeModel()

    monkeypatch.setattr(
        encoder_module,
        "load_e5_model",
        lambda supplied_config: invalid_model,
    )

    result = encoder_module.E5Encoder(config)

    with pytest.raises(ValueError, match="float32"):
        result.encode_queries(["A synthetic query"])


def test_encoder_validates_returned_row_count(
    monkeypatch,
    config,
):
    class InvalidRowsModel(FakeModel):
        def encode(self, texts, **kwargs):
            return np.ones((1, 384), dtype=np.float32)

    invalid_model = InvalidRowsModel()

    monkeypatch.setattr(
        encoder_module,
        "load_e5_model",
        lambda supplied_config: invalid_model,
    )

    result = encoder_module.E5Encoder(config)

    with pytest.raises(ValueError, match="expected_rows"):
        result.encode_queries(["First query", "Second query"])


@pytest.mark.slow
def test_real_model_encodes_english_and_hindi_queries():
    from multilingual_rag.embeddings.model import _local_snapshot_path

    config = E5Config()
    snapshot_path = _local_snapshot_path(config)

    if not (snapshot_path / "modules.json").is_file():
        pytest.skip("Pinned E5 snapshot is not available locally")

    real_encoder = encoder_module.E5Encoder(config)

    queries = [
        "What causes climate change?",
        "\u091c\u0932\u0935\u093e\u092f\u0941 \u092a\u0930\u093f\u0935\u0930\u094d\u0924\u0928 \u0915\u0947 \u092e\u0941\u0916\u094d\u092f \u0915\u093e\u0930\u0923 \u0915\u094d\u092f\u093e \u0939\u0948?",
    ]

    embeddings = real_encoder.encode_queries(queries)

    assert embeddings.shape == (
        len(queries),
        config.embedding_dimension,
    )
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(
        norms,
        np.ones(len(queries), dtype=np.float32),
        atol=1e-5,
    )
