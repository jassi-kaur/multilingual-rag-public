
import builtins
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings import model as model_module


APPROVED_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def successful_integrity_result(config):
    return {
        "files_checked": 9,
        "passed": 9,
        "failed": 0,
        "failures": [],
        "algorithm": "sha256",
        "model_name": config.model_name,
        "revision": config.revision,
    }


class FakeParameter:
    def __init__(self, dtype):
        self.dtype = dtype


class FakeModel:
    def __init__(
        self,
        embedding_dimension=384,
        parameter_dtypes=None,
        parameters=None,
    ):
        self._embedding_dimension = embedding_dimension
        self._parameters = (
            parameters
            if parameters is not None
            else [
                FakeParameter(dtype)
                for dtype in (
                    parameter_dtypes
                    if parameter_dtypes is not None
                    else ["float32"]
                )
            ]
        )
        self.max_seq_length = 128

    def parameters(self):
        return iter(self._parameters)

    def get_embedding_dimension(self):
        return self._embedding_dimension


def install_fake_model_dependencies(monkeypatch, fake_model):
    fake_torch = ModuleType("torch")
    fake_torch.float32 = "float32"

    fake_sentence_transformers = ModuleType("sentence_transformers")

    constructor_calls = []

    def fake_sentence_transformer(*args, **kwargs):
        constructor_calls.append((args, kwargs))
        return fake_model

    fake_sentence_transformers.SentenceTransformer = (
        fake_sentence_transformer
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        fake_sentence_transformers,
    )

    return constructor_calls


@pytest.fixture
def config():
    return E5Config()


@pytest.fixture
def snapshot_dir(tmp_path, config):
    path = (
        tmp_path
        / f"models--{config.model_name.replace('/', '--')}"
        / "snapshots"
        / config.revision
    )
    path.mkdir(parents=True)
    return path


def patch_successful_integrity(monkeypatch, config):
    monkeypatch.setattr(
        model_module,
        "verify_snapshot_integrity",
        lambda snapshot_dir, manifest_path: (
            successful_integrity_result(config)
        ),
    )


def test_local_snapshot_path_uses_hugging_face_cache_layout(
    tmp_path,
    config,
):
    expected = (
        tmp_path
        / f"models--{config.model_name.replace('/', '--')}"
        / "snapshots"
        / config.revision
    )
    expected.mkdir(parents=True)

    result = model_module._local_snapshot_path(config, tmp_path)

    assert result == expected
    assert result.name == config.revision


def test_local_snapshot_path_rejects_wrong_config_type(tmp_path):
    with pytest.raises(ValueError, match="E5Config"):
        model_module._local_snapshot_path("not-a-config", tmp_path)


def test_local_snapshot_path_returns_expected_path_when_snapshot_is_missing(
    tmp_path,
    config,
):
    expected = (
        tmp_path
        / f"models--{config.model_name.replace('/', '--')}"
        / "snapshots"
        / config.revision
    )

    result = model_module._local_snapshot_path(config, tmp_path)

    assert result == expected
    assert not result.exists()


def test_load_rejects_wrong_config_type():
    with pytest.raises(ValueError, match="E5Config"):
        model_module.load_e5_model("not-a-config")


def test_load_rejects_snapshot_with_wrong_revision_name(
    tmp_path,
    config,
):
    wrong_snapshot = tmp_path / "wrong-revision"
    wrong_snapshot.mkdir()

    with pytest.raises(ValueError, match="directory name"):
        model_module.load_e5_model(config, snapshot_dir=wrong_snapshot)


def test_load_raises_when_snapshot_directory_is_missing(
    tmp_path,
    config,
):
    missing_snapshot = tmp_path / config.revision

    with pytest.raises(FileNotFoundError, match="not available locally"):
        model_module.load_e5_model(config, snapshot_dir=missing_snapshot)


def test_integrity_exception_prevents_model_import_and_construction(
    monkeypatch,
    snapshot_dir,
    config,
):
    events = []

    def failing_integrity(snapshot, manifest):
        events.append("integrity")
        raise OSError("integrity check failed")

    monkeypatch.setattr(
        model_module,
        "verify_snapshot_integrity",
        failing_integrity,
    )

    original_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        if name in {"torch", "sentence_transformers"}:
            events.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracking_import)

    with pytest.raises(RuntimeError, match="integrity verification raised"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)

    assert events == ["integrity"]


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {
            "files_checked": 8,
            "passed": 8,
            "failed": 0,
            "failures": [],
            "algorithm": "sha256",
            "model_name": "intfloat/multilingual-e5-small",
            "revision": APPROVED_REVISION,
        },
        {
            "files_checked": 9,
            "passed": 8,
            "failed": 1,
            "failures": ["mismatch"],
            "algorithm": "sha256",
            "model_name": "intfloat/multilingual-e5-small",
            "revision": APPROVED_REVISION,
        },
        {
            "files_checked": 9,
            "passed": 9,
            "failed": 0,
            "failures": [],
            "algorithm": "sha256",
            "model_name": "another/model",
            "revision": APPROVED_REVISION,
        },
        {
            "files_checked": 9,
            "passed": 9,
            "failed": 0,
            "failures": [],
            "algorithm": "sha256",
            "model_name": "intfloat/multilingual-e5-small",
            "revision": "wrong-revision",
        },
    ],
)
def test_integrity_failure_result_prevents_model_construction(
    monkeypatch,
    snapshot_dir,
    config,
    result,
):
    monkeypatch.setattr(
        model_module,
        "verify_snapshot_integrity",
        lambda snapshot, manifest: result,
    )

    with pytest.raises(RuntimeError, match="integrity verification failed"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)


@pytest.mark.parametrize(
    "result",
    [
        None,
        {
            "files_checked": 8,
            "passed": 8,
            "failed": 0,
            "failures": [],
            "algorithm": "sha256",
            "model_name": "intfloat/multilingual-e5-small",
            "revision": APPROVED_REVISION,
        },
        {
            "files_checked": 9,
            "passed": 9,
            "failed": 0,
            "failures": [],
            "algorithm": "sha256",
            "model_name": "another/model",
            "revision": APPROVED_REVISION,
        },
    ],
)
def test_returned_integrity_failure_prevents_model_construction(
    monkeypatch,
    snapshot_dir,
    config,
    result,
):
    constructor_calls = []

    monkeypatch.setattr(
        model_module,
        "verify_snapshot_integrity",
        lambda snapshot, manifest: result,
    )

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "float32"

    fake_sentence_transformers = ModuleType("sentence_transformers")

    def fake_constructor(*args, **kwargs):
        constructor_calls.append((args, kwargs))
        return FakeModel()

    fake_sentence_transformers.SentenceTransformer = fake_constructor

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        fake_sentence_transformers,
    )

    with pytest.raises(RuntimeError, match="integrity verification failed"):
        model_module.load_e5_model(
            config,
            snapshot_dir=snapshot_dir,
        )

    assert constructor_calls == []


def test_successful_load_uses_verified_local_snapshot_and_expected_settings(
    monkeypatch,
    snapshot_dir,
    config,
):
    patch_successful_integrity(monkeypatch, config)

    fake_model = FakeModel()
    constructor_calls = install_fake_model_dependencies(
        monkeypatch,
        fake_model,
    )

    result = model_module.load_e5_model(
        config,
        snapshot_dir=snapshot_dir,
        manifest_path="test-manifest.json",
    )

    assert result is fake_model
    assert len(constructor_calls) == 1

    args, kwargs = constructor_calls[0]

    assert args == (str(snapshot_dir),)
    assert kwargs == {
        "device": config.device,
        "local_files_only": True,
        "trust_remote_code": False,
    }

    assert "model_kwargs" not in kwargs
    assert fake_model.max_seq_length == config.max_seq_length


def test_integrity_verification_happens_before_model_construction(
    monkeypatch,
    snapshot_dir,
    config,
):
    events = []

    def successful_integrity(snapshot, manifest):
        events.append("integrity")
        return successful_integrity_result(config)

    monkeypatch.setattr(
        model_module,
        "verify_snapshot_integrity",
        successful_integrity,
    )

    fake_model = FakeModel()

    def fake_constructor(*args, **kwargs):
        events.append("model_construction")
        return fake_model

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "float32"

    fake_sentence_transformers = ModuleType("sentence_transformers")
    fake_sentence_transformers.SentenceTransformer = fake_constructor

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        fake_sentence_transformers,
    )

    model_module.load_e5_model(config, snapshot_dir=snapshot_dir)

    assert events == ["integrity", "model_construction"]


def test_load_rejects_empty_model_parameters(
    monkeypatch,
    snapshot_dir,
    config,
):
    patch_successful_integrity(monkeypatch, config)

    fake_model = FakeModel(parameters=[])
    install_fake_model_dependencies(monkeypatch, fake_model)

    with pytest.raises(RuntimeError, match="no parameters"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)


def test_load_rejects_non_float32_parameters(
    monkeypatch,
    snapshot_dir,
    config,
):
    patch_successful_integrity(monkeypatch, config)

    fake_model = FakeModel(parameter_dtypes=["float32", "float16"])
    install_fake_model_dependencies(monkeypatch, fake_model)

    with pytest.raises(RuntimeError, match="float32"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)


def test_load_rejects_missing_embedding_dimension(
    monkeypatch,
    snapshot_dir,
    config,
):
    patch_successful_integrity(monkeypatch, config)

    fake_model = FakeModel(embedding_dimension=None)
    install_fake_model_dependencies(monkeypatch, fake_model)

    with pytest.raises(RuntimeError, match="did not report"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)


def test_load_rejects_wrong_embedding_dimension(
    monkeypatch,
    snapshot_dir,
    config,
):
    patch_successful_integrity(monkeypatch, config)

    fake_model = FakeModel(embedding_dimension=256)
    install_fake_model_dependencies(monkeypatch, fake_model)

    with pytest.raises(RuntimeError, match="embedding dimension"):
        model_module.load_e5_model(config, snapshot_dir=snapshot_dir)


@pytest.mark.slow
def test_real_model_load_has_fast_consistent_tokenizer(config):
    from transformers import PreTrainedTokenizerFast

    from multilingual_rag.embeddings.model import (
        _local_snapshot_path,
        load_e5_model,
    )
    from multilingual_rag.embeddings.tokenizer_validation import (
        load_pinned_tokenizer,
    )

    snapshot_path = _local_snapshot_path(config)

    if not (snapshot_path / "modules.json").is_file():
        pytest.skip("Pinned E5 snapshot is not available locally")

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        model = load_e5_model(config, snapshot_dir=snapshot_path)

    assert isinstance(model.tokenizer, PreTrainedTokenizerFast)
    assert model.tokenizer.is_fast is True
    assert not [
        warning
        for warning in caught
        if issubclass(warning.category, FutureWarning)
    ]

    reference_tokenizer = load_pinned_tokenizer(config)

    synthetic_texts = [
        "This is a synthetic English sentence for tokenizer validation.",
        "यह टोकनाइज़र सत्यापन के लिए एक कृत्रिम हिंदी वाक्य है।",
    ]

    for text in synthetic_texts:
        model_token_count = len(
            model.tokenizer(
                text,
                add_special_tokens=True,
            )["input_ids"]
        )

        reference_token_count = len(
            reference_tokenizer(
                text,
                add_special_tokens=True,
            )["input_ids"]
        )

        assert model_token_count == reference_token_count
