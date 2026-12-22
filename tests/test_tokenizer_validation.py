import json

import pytest

from multilingual_rag.embeddings import E5Config
from multilingual_rag.embeddings.tokenizer_validation import (
    load_pinned_tokenizer,
    validate_persisted_chunks,
)
from multilingual_rag.ingestion.chunk_config import ChunkConfig
from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata


class FakeFastTokenizer:
    is_fast = True
    model_max_length = 512

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
    ):
        token_count = sum(not character.isspace() for character in text)

        input_ids = list(range(token_count))

        if add_special_tokens:
            input_ids = [0] + input_ids + [2]

        return {"input_ids": input_ids}


class FakeSlowTokenizer(FakeFastTokenizer):
    is_fast = False


def make_chunk(text, token_count, index=0):
    document_id = f"doc_{'a' * 64}"

    identity = {
        "page_number": 1,
        "chunk_index": index,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
    }

    data = {
        "chunk_id": generate_chunk_id(document_id, identity),
        "document_id": document_id,
        "source": "sample.pdf",
        **identity,
        "token_count": token_count,
        "page_diagnostics": {
            "classification": "TEXT",
            "character_count": 100,
            "low_text": False,
            "contains_images": False,
            "ocr_candidate": False,
            "review_recommended": False,
        },
    }

    return ChunkMetadata.model_validate(data)


def write_chunks(path, chunks):
    path.write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in chunks),
        encoding="utf-8",
    )


def test_valid_persisted_chunks_pass(tmp_path):
    path = tmp_path / "chunks.jsonl"
    tokenizer = FakeFastTokenizer()

    text = "Hello multilingual RAG"
    actual_count = tokenizer(
        "passage: " + text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]

    write_chunks(
        path,
        [make_chunk(text, len(actual_count))],
    )

    result = validate_persisted_chunks(path, tokenizer=tokenizer)

    assert result["chunks_checked"] == 1
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert result["failures"] == []
    assert result["max_chunk_tokens"] == 450
    assert result["model_max_seq_length"] == 512


def test_persisted_token_count_mismatch_is_reported(tmp_path):
    path = tmp_path / "chunks.jsonl"
    text = "Hello multilingual RAG"

    write_chunks(path, [make_chunk(text, 999)])

    result = validate_persisted_chunks(
        path,
        tokenizer=FakeFastTokenizer(),
    )

    assert result["passed"] == 0
    assert result["failed"] == 1
    assert result["failures"][0]["issues"] == [
        "persisted_token_count_mismatch"
    ]


def test_chunk_exceeding_configured_limit_is_reported(tmp_path):
    path = tmp_path / "chunks.jsonl"
    text = "a" * 451

    write_chunks(path, [make_chunk(text, 451)])

    result = validate_persisted_chunks(
        path,
        tokenizer=FakeFastTokenizer(),
    )

    assert result["failed"] == 1
    assert "chunk_token_limit_exceeded" in result["failures"][0]["issues"]


def test_chunk_exceeding_model_limit_is_reported(tmp_path):
    path = tmp_path / "chunks.jsonl"
    text = "a" * 513

    write_chunks(path, [make_chunk(text, 513)])

    result = validate_persisted_chunks(
        path,
        tokenizer=FakeFastTokenizer(),
    )

    assert result["failed"] == 1
    assert "model_sequence_limit_exceeded" in result["failures"][0]["issues"]


def test_empty_metadata_file_is_rejected(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no records"):
        validate_persisted_chunks(
            path,
            tokenizer=FakeFastTokenizer(),
        )


def test_malformed_metadata_record_is_rejected(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        validate_persisted_chunks(
            path,
            tokenizer=FakeFastTokenizer(),
        )


def test_missing_metadata_file_is_rejected(tmp_path):
    path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        validate_persisted_chunks(
            path,
            tokenizer=FakeFastTokenizer(),
        )


def test_slow_tokenizer_is_rejected(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_chunks(path, [make_chunk("Hello", 5)])

    with pytest.raises(ValueError, match="fast tokenizer"):
        validate_persisted_chunks(
            path,
            tokenizer=FakeSlowTokenizer(),
        )


def test_wrong_tokenizer_max_length_is_rejected(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_chunks(path, [make_chunk("Hello", 5)])

    tokenizer = FakeFastTokenizer()
    tokenizer.model_max_length = 256

    with pytest.raises(ValueError, match="model_max_length"):
        validate_persisted_chunks(path, tokenizer=tokenizer)


def test_tokenizer_loader_uses_pinned_local_arguments(monkeypatch):
    import multilingual_rag.embeddings.tokenizer_validation as module

    captured = {}

    def fake_from_pretrained(model_name, **kwargs):
        captured["model_name"] = model_name
        captured.update(kwargs)
        return FakeFastTokenizer()

    monkeypatch.setattr(
        module.AutoTokenizer,
        "from_pretrained",
        fake_from_pretrained,
    )

    config = E5Config()
    tokenizer = load_pinned_tokenizer(config)

    assert isinstance(tokenizer, FakeFastTokenizer)
    assert captured == {
        "model_name": config.model_name,
        "revision": config.revision,
        "local_files_only": True,
        "use_fast": True,
    }


def test_failure_report_does_not_expose_chunk_text(tmp_path):
    path = tmp_path / "chunks.jsonl"
    private_text = "PRIVATE_CHUNK_TEXT_DO_NOT_PRINT"

    write_chunks(path, [make_chunk(private_text, 999)])

    result = validate_persisted_chunks(
        path,
        tokenizer=FakeFastTokenizer(),
    )

    assert private_text not in json.dumps(result)
    assert "chunk_id" in result["failures"][0]
    assert "actual_token_count" in result["failures"][0]


def test_validator_rejects_mismatched_prefixes(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_chunks(path, [make_chunk("Hello", 5)])

    custom_chunk_config = ChunkConfig(prefix="different: ")

    with pytest.raises(ValueError, match="prefixes must match"):
        validate_persisted_chunks(
            path,
            tokenizer=FakeFastTokenizer(),
            chunk_config=custom_chunk_config,
        )
