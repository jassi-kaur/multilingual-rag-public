"""Synthetic tests for FAISS index construction and retrieval."""

import json
from dataclasses import replace
from types import MappingProxyType

import faiss
import numpy as np
import pytest

import multilingual_rag.retrieval.faiss_index as faiss_module
from multilingual_rag.embeddings.integrity import sha256_chunk_ids
from multilingual_rag.ingestion.chunk_identity import generate_chunk_id
from multilingual_rag.ingestion.metadata_schema import ChunkMetadata

from multilingual_rag.retrieval.corpus import LoadedCorpus
from multilingual_rag.retrieval.faiss_index import (
    EMBEDDING_DIMENSION,
    LoadedFaissIndex,
    build_faiss_index,
    search_faiss,
    load_faiss_index,
    save_faiss_index,
)

from multilingual_rag.retrieval.search import search_corpus

def _make_chunk(index: int) -> ChunkMetadata:
    """Create valid synthetic chunk metadata."""

    document_id = f"doc_{'a' * 64}"
    text = f"Private synthetic FAISS fixture text {index}"

    chunk_data = {
        "document_id": document_id,
        "source": "synthetic.pdf",
        "page_number": index + 1,
        "chunk_index": index,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
        "token_count": 8,
        "page_diagnostics": {
            "classification": "TEXT",
            "character_count": 100,
            "low_text": False,
            "contains_images": False,
            "ocr_candidate": False,
            "review_recommended": False,
        },
    }

    chunk_data["chunk_id"] = generate_chunk_id(
        document_id,
        chunk_data,
    )

    return ChunkMetadata.model_validate(chunk_data)


def _make_corpus(
    vectors: np.ndarray,
    chunk_ids: tuple[str, ...] | None = None,
) -> LoadedCorpus:
    """Create a synthetic corpus with a valid source manifest."""

    chunks = tuple(
        _make_chunk(index)
        for index in range(vectors.shape[0])
    )

    generated_ids = tuple(
        chunk.chunk_id for chunk in chunks
    )

    selected_ids = (
        generated_ids if chunk_ids is None else chunk_ids
    )

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    source_manifest = {
        "artifact_type": "multilingual_e5_embeddings",
        "scope": "full",
        "model": {
            "model_name": "intfloat/multilingual-e5-small",
            "revision": (
                "614241f622f53c4eeff9890bdc4f31cfecc418b3"
            ),
        },
        "corpus": {
            "chunk_count": len(selected_ids),
            "chunk_id_sequence_sha256": sha256_chunk_ids(
                list(selected_ids)
            ),
        },
        "vectors": {
            "sha256": "a" * 64,
        },
        "chunk_ids": list(selected_ids),
    }

    return LoadedCorpus(
        scope="full",
        vectors=vectors,
        chunk_ids=selected_ids,
        chunks_by_id=MappingProxyType(chunks_by_id),
        manifest=MappingProxyType(source_manifest),
    )

def _make_valid_corpus() -> LoadedCorpus:
    """Create three normalized vectors with distinct query scores."""

    scores = (0.2, 1.0, 0.6)

    vectors = np.zeros(
        (len(scores), EMBEDDING_DIMENSION),
        dtype=np.float32,
    )

    for index, score in enumerate(scores):
        vectors[index, 0] = score
        vectors[index, 1] = np.sqrt(1.0 - score**2)

    return _make_corpus(vectors)


def _make_query() -> np.ndarray:
    """Create one normalized synthetic query."""

    query = np.zeros(
        (1, EMBEDDING_DIMENSION),
        dtype=np.float32,
    )
    query[0, 0] = 1.0

    return query


@pytest.fixture
def synthetic_corpus() -> LoadedCorpus:
    """Provide a valid synthetic corpus."""

    return _make_valid_corpus()


def test_build_faiss_index_creates_exact_inner_product_index(
    synthetic_corpus,
):
    loaded = build_faiss_index(synthetic_corpus)

    assert isinstance(loaded, LoadedFaissIndex)
    assert isinstance(loaded.index, faiss.IndexFlatIP)
    assert loaded.index.d == EMBEDDING_DIMENSION
    assert loaded.index.ntotal == len(synthetic_corpus.chunk_ids)
    assert loaded.corpus is synthetic_corpus


def test_build_faiss_index_rejects_invalid_corpus_type():
    with pytest.raises(
        ValueError,
        match="corpus must be a LoadedCorpus instance",
    ):
        build_faiss_index(object())


def test_build_faiss_index_rejects_non_2d_vectors(
    synthetic_corpus,
):
    invalid_corpus = replace(
        synthetic_corpus,
        vectors=synthetic_corpus.vectors[0],
    )

    with pytest.raises(
        ValueError,
        match="corpus vectors must be a 2-D array",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_wrong_dtype(
    synthetic_corpus,
):
    invalid_corpus = replace(
        synthetic_corpus,
        vectors=synthetic_corpus.vectors.astype(np.float64),
    )

    with pytest.raises(
        ValueError,
        match="corpus vectors must have dtype float32",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_wrong_dimension(
    synthetic_corpus,
):
    invalid_vectors = np.zeros(
        (3, EMBEDDING_DIMENSION - 1),
        dtype=np.float32,
    )

    invalid_corpus = replace(
        synthetic_corpus,
        vectors=invalid_vectors,
    )

    with pytest.raises(
        ValueError,
        match="corpus vectors must have 384 dimensions",
    ):
        build_faiss_index(invalid_corpus)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_build_faiss_index_rejects_non_finite_vectors(
    synthetic_corpus,
    invalid_value,
):
    invalid_vectors = synthetic_corpus.vectors.copy()
    invalid_vectors[0, 0] = invalid_value

    invalid_corpus = replace(
        synthetic_corpus,
        vectors=invalid_vectors,
    )

    with pytest.raises(
        ValueError,
        match="corpus vectors must contain only finite values",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_empty_corpus(
    synthetic_corpus,
):
    invalid_corpus = replace(
        synthetic_corpus,
        vectors=np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32,
        ),
        chunk_ids=(),
    )

    with pytest.raises(
        ValueError,
        match="corpus must contain at least one vector",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_vector_count_mismatch(
    synthetic_corpus,
):
    invalid_corpus = replace(
        synthetic_corpus,
        chunk_ids=synthetic_corpus.chunk_ids[:2],
    )

    with pytest.raises(
        ValueError,
        match="corpus vector count must match the number of chunk IDs",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_duplicate_chunk_ids(
    synthetic_corpus,
):
    duplicate_ids = (
        synthetic_corpus.chunk_ids[0],
        synthetic_corpus.chunk_ids[0],
        synthetic_corpus.chunk_ids[2],
    )

    invalid_corpus = replace(
        synthetic_corpus,
        chunk_ids=duplicate_ids,
    )

    with pytest.raises(
        ValueError,
        match="corpus chunk IDs must be unique",
    ):
        build_faiss_index(invalid_corpus)


def test_build_faiss_index_rejects_non_normalized_vectors(
    synthetic_corpus,
):
    invalid_corpus = replace(
        synthetic_corpus,
        vectors=synthetic_corpus.vectors * 2.0,
    )

    with pytest.raises(
        ValueError,
        match="corpus vectors must be L2-normalized",
    ):
        build_faiss_index(invalid_corpus)


def test_search_faiss_returns_best_chunk_not_row_zero(
    synthetic_corpus,
):
    loaded = build_faiss_index(synthetic_corpus)

    results = search_faiss(
        loaded=loaded,
        query_embedding=_make_query(),
        k=3,
    )

    expected_ids = [
        synthetic_corpus.chunk_ids[1],
        synthetic_corpus.chunk_ids[2],
        synthetic_corpus.chunk_ids[0],
    ]

    assert [result.chunk_id for result in results] == expected_ids
    assert [result.rank for result in results] == [1, 2, 3]

    np.testing.assert_allclose(
        [result.score for result in results],
        [1.0, 0.6, 0.2],
        rtol=1e-6,
        atol=1e-6,
    )


def test_search_faiss_breaks_exact_ties_by_chunk_id(
    synthetic_corpus,
):
    descending_ids = tuple(
        sorted(
            synthetic_corpus.chunk_ids,
            reverse=True,
        )
    )

    tied_vectors = np.zeros(
        (3, EMBEDDING_DIMENSION),
        dtype=np.float32,
    )
    tied_vectors[:, 0] = 1.0

    tied_corpus = replace(
        synthetic_corpus,
        vectors=tied_vectors,
        chunk_ids=descending_ids,
    )

    loaded = build_faiss_index(tied_corpus)

    results = search_faiss(
        loaded=loaded,
        query_embedding=_make_query(),
        k=3,
    )

    assert [result.chunk_id for result in results] == sorted(
        descending_ids
    )
    assert [result.rank for result in results] == [1, 2, 3]


@pytest.mark.parametrize(
    ("k", "expected_count"),
    [
        (1, 1),
        (3, 3),
        (10, 3),
    ],
)
def test_search_faiss_respects_top_k(
    synthetic_corpus,
    k,
    expected_count,
):
    loaded = build_faiss_index(synthetic_corpus)

    results = search_faiss(
        loaded=loaded,
        query_embedding=_make_query(),
        k=k,
    )

    assert len(results) == expected_count
    assert [result.rank for result in results] == list(
        range(1, expected_count + 1)
    )


def test_search_faiss_matches_numpy_retrieval(
    synthetic_corpus,
):
    loaded = build_faiss_index(synthetic_corpus)
    query = _make_query()

    faiss_results = search_faiss(
        loaded=loaded,
        query_embedding=query,
        k=3,
    )

    numpy_results = search_corpus(
        corpus=synthetic_corpus,
        query_embedding=query,
        k=3,
    )

    assert [result.chunk_id for result in faiss_results] == [
        result.chunk_id for result in numpy_results
    ]

    np.testing.assert_allclose(
        [result.score for result in faiss_results],
        [result.score for result in numpy_results],
        rtol=1e-6,
        atol=1e-6,
    )

    assert [result.rank for result in faiss_results] == [
        result.rank for result in numpy_results
    ]


class _FakeSearchIndex:
    """Small synthetic index for testing invalid FAISS positions."""

    def __init__(self, positions: np.ndarray):
        self.positions = positions
        self.ntotal = 3
        self.d = EMBEDDING_DIMENSION

    def search(self, query: np.ndarray, k: int):
        scores = np.array(
            [[0.9, 0.8, 0.7]],
            dtype=np.float32,
        )

        return scores, self.positions


def test_search_faiss_rejects_negative_positions(
    synthetic_corpus,
):
    fake_index = _FakeSearchIndex(
        np.array([[0, -1, 2]], dtype=np.int64)
    )

    loaded = LoadedFaissIndex(
        index=fake_index,
        corpus=synthetic_corpus,
    )

    with pytest.raises(
        ValueError,
        match="FAISS search returned an invalid position",
    ):
        search_faiss(
            loaded=loaded,
            query_embedding=_make_query(),
            k=3,
        )


def test_search_faiss_rejects_repeated_positions(
    synthetic_corpus,
):
    fake_index = _FakeSearchIndex(
        np.array([[0, 0, 2]], dtype=np.int64)
    )

    loaded = LoadedFaissIndex(
        index=fake_index,
        corpus=synthetic_corpus,
    )

    with pytest.raises(
        ValueError,
        match="FAISS search returned repeated positions",
    ):
        search_faiss(
            loaded=loaded,
            query_embedding=_make_query(),
            k=3,
        )

def _save_synthetic_index(tmp_path):
    """Save a synthetic FAISS index into a temporary directory."""

    corpus = _make_valid_corpus()
    loaded = build_faiss_index(corpus)
    directory = tmp_path / "faiss-index"

    summary = save_faiss_index(
        loaded,
        directory,
    )

    return corpus, directory, summary


def test_faiss_persistence_round_trip(tmp_path):
    corpus, directory, summary = _save_synthetic_index(tmp_path)

    loaded = load_faiss_index(
        directory,
        corpus,
    )

    assert isinstance(loaded, LoadedFaissIndex)
    assert isinstance(loaded.index, faiss.IndexFlatIP)
    assert loaded.corpus is corpus
    assert loaded.index.ntotal == len(corpus.chunk_ids)

    assert summary["scope"] == "full"
    assert summary["vector_count"] == len(corpus.chunk_ids)
    assert summary["dimension"] == EMBEDDING_DIMENSION

    assert (directory / "index.faiss").is_file()
    assert (directory / "chunk_ids.json").is_file()
    assert (directory / "index_manifest.json").is_file()

    results = search_faiss(
        loaded,
        _make_query(),
        k=3,
    )

    assert [result.chunk_id for result in results] == [
        result.chunk_id
        for result in search_faiss(
            build_faiss_index(corpus),
            _make_query(),
            k=3,
        )
    ]


def test_save_faiss_index_refuses_existing_target(tmp_path):
    corpus = _make_valid_corpus()
    loaded = build_faiss_index(corpus)
    target = tmp_path / "existing-index"
    target.mkdir()

    with pytest.raises(
        FileExistsError,
        match="already exists",
    ):
        save_faiss_index(loaded, target)


@pytest.mark.parametrize(
    "filename",
    [
        "index.faiss",
        "chunk_ids.json",
        "index_manifest.json",
    ],
)
def test_load_faiss_index_rejects_missing_files(
    tmp_path,
    filename,
):
    corpus, directory, _ = _save_synthetic_index(tmp_path)
    (directory / filename).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Required FAISS file is missing",
    ):
        load_faiss_index(directory, corpus)


def test_load_faiss_index_rejects_changed_index_bytes(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)
    index_path = directory / "index.faiss"

    index_bytes = bytearray(index_path.read_bytes())
    index_bytes[0] ^= 1
    index_path.write_bytes(index_bytes)

    with pytest.raises(
        ValueError,
        match="index_sha256",
    ):
        load_faiss_index(directory, corpus)


def test_load_faiss_index_rejects_changed_sidecar_bytes(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    sidecar_path = directory / "chunk_ids.json"
    sidecar_path.write_bytes(b"[]\n")

    with pytest.raises(
        ValueError,
        match="sidecar_sha256",
    ):
        load_faiss_index(directory, corpus)


@pytest.mark.parametrize(
    ("field_name", "changed_value"),
    [
        ("format_version", "9.9.9"),
        ("scope", "public"),
        ("index_type", "IndexIVFFlat"),
        ("metric", "l2"),
        ("dimension", 123),
        ("vector_count", 999),
        ("faiss_version", "0.0.0"),
        ("model_name", "different-model"),
        ("model_revision", "different-revision"),
        ("chunk_id_sequence_sha256", "b" * 64),
        ("chunk_metadata_sha256", "b" * 64),
        ("vector_sha256", "b" * 64),
        ("index_sha256", "b" * 64),
        ("sidecar_sha256", "b" * 64),
    ],
)
def test_load_faiss_index_rejects_edited_manifest_fields(
    tmp_path,
    field_name,
    changed_value,
):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    manifest_path = directory / "index_manifest.json"
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    manifest[field_name] = changed_value

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="manifest field",
    ):
        load_faiss_index(directory, corpus)


def test_load_faiss_index_rejects_duplicate_manifest_keys(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    manifest_path = directory / "index_manifest.json"
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest_text = json.dumps(manifest, indent=2)
    manifest_text = manifest_text[:-1] + (
        ',\n  "scope": "full"\n}'
    )
    manifest_path.write_text(
        manifest_text,
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate JSON key",
    ):
        load_faiss_index(directory, corpus)


def test_load_faiss_index_rejects_wrong_source_scope(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    wrong_scope_corpus = replace(
        corpus,
        scope="public",
    )

    with pytest.raises(
        ValueError,
        match="scope",
    ):
        load_faiss_index(directory, wrong_scope_corpus)


def test_load_faiss_index_rejects_changed_source_vectors(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    changed_vectors = corpus.vectors.copy()
    changed_vectors[0] *= -1.0

    changed_corpus = replace(
        corpus,
        vectors=changed_vectors,
    )

    with pytest.raises(
        ValueError,
        match="vectors do not exactly match",
    ):
        load_faiss_index(directory, changed_corpus)


def test_load_faiss_index_rejects_changed_source_chunk_ids(tmp_path):
    corpus, directory, _ = _save_synthetic_index(tmp_path)

    changed_ids = tuple(reversed(corpus.chunk_ids))
    changed_corpus = replace(
        corpus,
        chunk_ids=changed_ids,
    )

    with pytest.raises(ValueError):
        load_faiss_index(directory, changed_corpus)


def test_save_faiss_index_cleans_temporary_directory_after_failure(
    tmp_path,
    monkeypatch,
):
    corpus = _make_valid_corpus()
    loaded = build_faiss_index(corpus)
    target = tmp_path / "faiss-index"

    def fail_verification(directory, source_corpus):
        raise ValueError("synthetic verification failure")

    monkeypatch.setattr(
        faiss_module,
        "load_faiss_index",
        fail_verification,
    )

    with pytest.raises(
        ValueError,
        match="synthetic verification failure",
    ):
        save_faiss_index(loaded, target)

    assert not target.exists()

    temporary_directories = list(
        tmp_path.glob(".faiss-index.tmp-*")
    )
    assert temporary_directories == []
