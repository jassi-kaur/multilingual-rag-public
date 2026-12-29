
"""Synthetic tests for NumPy versus FAISS comparison and CLI."""

import json
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import multilingual_rag.evaluation.compare_backends as comparison

from multilingual_rag.retrieval.corpus import LoadedCorpus
from multilingual_rag.retrieval.faiss_index import LoadedFaissIndex


DIMENSION = 384

CHUNK_IDS = (
    "private-id-alpha",
    "private-id-beta",
    "private-id-gamma",
)

PRIVATE_TEXT = "PRIVATE SYNTHETIC CHUNK TEXT"


def _make_corpus() -> LoadedCorpus:
    """Create a small synthetic corpus."""

    vectors = np.zeros(
        (3, DIMENSION),
        dtype=np.float32,
    )

    vectors[:, 0] = 1.0

    return LoadedCorpus(
        scope="full",
        vectors=vectors,
        chunk_ids=CHUNK_IDS,
        chunks_by_id=MappingProxyType({}),
        manifest=MappingProxyType({"scope": "full"}),
    )


def _make_loaded_faiss(
    corpus: LoadedCorpus,
) -> LoadedFaissIndex:
    """Create a lightweight synthetic loaded-index wrapper."""

    index = SimpleNamespace(
        ntotal=len(corpus.chunk_ids),
        d=DIMENSION,
    )

    return LoadedFaissIndex(
        index=index,
        corpus=corpus,
    )


def _make_results(
    scores: dict[str, float],
    ranking: tuple[str, ...],
) -> list[SimpleNamespace]:
    """Create synthetic search results in an explicit order."""

    return [
        SimpleNamespace(
            chunk_id=chunk_id,
            score=scores[chunk_id],
            rank=rank,
            text=PRIVATE_TEXT,
        )
        for rank, chunk_id in enumerate(ranking, start=1)
    ]


def _run_comparison(
    monkeypatch,
    numpy_scores: dict[str, float],
    numpy_ranking: tuple[str, ...],
    faiss_scores: dict[str, float],
    faiss_ranking: tuple[str, ...],
) -> dict:
    """Run the comparison with controlled synthetic backend results."""

    corpus = _make_corpus()
    loaded = _make_loaded_faiss(corpus)

    monkeypatch.setattr(
        comparison,
        "search_corpus",
        lambda **kwargs: _make_results(
            numpy_scores,
            numpy_ranking,
        ),
    )

    monkeypatch.setattr(
        comparison,
        "search_faiss",
        lambda **kwargs: _make_results(
            faiss_scores,
            faiss_ranking,
        ),
    )

    query_vectors = np.zeros(
        (1, DIMENSION),
        dtype=np.float32,
    )
    query_vectors[0, 0] = 1.0

    return comparison.compare_backends(
        corpus=corpus,
        loaded_faiss=loaded,
        query_vectors=query_vectors,
    )


def test_compare_backends_full_match(monkeypatch):
    """Identical scores and rankings must produce full agreement."""

    scores = {
        CHUNK_IDS[0]: 0.9,
        CHUNK_IDS[1]: 0.7,
        CHUNK_IDS[2]: 0.5,
    }

    report = _run_comparison(
        monkeypatch,
        scores,
        CHUNK_IDS,
        scores.copy(),
        CHUNK_IDS,
    )

    assert report["query_count"] == 1
    assert report["largest_absolute_score_difference"] == 0.0
    assert report["mean_absolute_score_difference"] == 0.0
    assert report["full_ranking_agreement"]["count"] == 1
    assert report["full_ranking_agreement"]["rate"] == 1.0
    assert report["passed"] is True

    assert report["ranking_mismatches"] == {
        "total": 0,
        "numerical": 0,
        "genuine": 0,
    }

    assert report["top_k_agreement"]["1"]["same_order_count"] == 1
    assert report["top_k_agreement"]["3"]["same_set_count"] == 1


def test_compare_backends_exact_tie(monkeypatch):
    """Exact ties must be counted without inventing a score gap."""

    scores = {
        CHUNK_IDS[0]: 0.9,
        CHUNK_IDS[1]: 0.9,
        CHUNK_IDS[2]: 0.5,
    }

    report = _run_comparison(
        monkeypatch,
        scores,
        CHUNK_IDS,
        scores.copy(),
        CHUNK_IDS,
    )

    assert report["exact_adjacent_tie_count"] == 1

    assert (
        report["smallest_nonzero_adjacent_score_gap"]
        == pytest.approx(0.4)
    )

    assert report["full_ranking_agreement"]["count"] == 1


def test_compare_backends_near_tie_swap(monkeypatch):
    """A forced swap inside the near-tie threshold is numerical."""

    numpy_scores = {
        CHUNK_IDS[0]: 0.900000,
        CHUNK_IDS[1]: 0.899999,
        CHUNK_IDS[2]: 0.500000,
    }

    faiss_scores = {
        CHUNK_IDS[0]: 0.899999,
        CHUNK_IDS[1]: 0.900000,
        CHUNK_IDS[2]: 0.500000,
    }

    report = _run_comparison(
        monkeypatch,
        numpy_scores,
        CHUNK_IDS,
        faiss_scores,
        (
            CHUNK_IDS[1],
            CHUNK_IDS[0],
            CHUNK_IDS[2],
        ),
    )

    assert report["full_ranking_agreement"]["count"] == 0
    assert report["ranking_mismatches"]["total"] == 1
    assert report["ranking_mismatches"]["numerical"] == 1
    assert report["ranking_mismatches"]["genuine"] == 0


def test_compare_backends_genuine_mismatch(monkeypatch):
    """An inconsistent, non-near-tie ordering is genuine."""

    numpy_scores = {
        CHUNK_IDS[0]: 0.9,
        CHUNK_IDS[1]: 0.7,
        CHUNK_IDS[2]: 0.5,
    }

    faiss_scores = numpy_scores.copy()

    report = _run_comparison(
        monkeypatch,
        numpy_scores,
        CHUNK_IDS,
        faiss_scores,
        (
            CHUNK_IDS[1],
            CHUNK_IDS[0],
            CHUNK_IDS[2],
        ),
    )

    assert report["largest_absolute_score_difference"] == 0.0
    assert report["near_tie_threshold"] == 0.0
    assert report["ranking_mismatches"]["total"] == 1
    assert report["ranking_mismatches"]["numerical"] == 0
    assert report["ranking_mismatches"]["genuine"] == 1


def test_compare_backends_large_score_error_and_swap(monkeypatch):
    """Large score errors must not inflate the near-tie threshold."""

    numpy_scores = {
        CHUNK_IDS[0]: 0.9,
        CHUNK_IDS[1]: 0.7,
        CHUNK_IDS[2]: 0.5,
    }

    faiss_scores = {
        CHUNK_IDS[0]: 0.7,
        CHUNK_IDS[1]: 0.9,
        CHUNK_IDS[2]: 0.5,
    }

    report = _run_comparison(
        monkeypatch,
        numpy_scores,
        CHUNK_IDS,
        faiss_scores,
        (
            CHUNK_IDS[1],
            CHUNK_IDS[0],
            CHUNK_IDS[2],
        ),
    )

    assert report["largest_absolute_score_difference"] == pytest.approx(
        0.2
    )

    assert report["max_allowed_score_difference"] == 1e-6
    assert report["near_tie_threshold"] == pytest.approx(2e-6)
    assert report["ranking_mismatches"]["total"] == 1
    assert report["ranking_mismatches"]["numerical"] == 0
    assert report["ranking_mismatches"]["genuine"] == 1
    assert report["passed"] is False


def test_compare_backends_report_contains_no_chunk_ids_or_text(
    monkeypatch,
):
    """The returned report must expose aggregate metrics only."""

    scores = {
        CHUNK_IDS[0]: 0.9,
        CHUNK_IDS[1]: 0.7,
        CHUNK_IDS[2]: 0.5,
    }

    report = _run_comparison(
        monkeypatch,
        scores,
        CHUNK_IDS,
        scores.copy(),
        CHUNK_IDS,
    )

    serialized = repr(report)

    for chunk_id in CHUNK_IDS:
        assert chunk_id not in serialized

    assert PRIVATE_TEXT not in serialized
    assert "chunk_id" not in serialized
    assert "document_id" not in serialized
    assert "text" not in serialized


def _install_cli_stubs(
    monkeypatch,
    *,
    comparison_passed=True,
):
    """Install fake corpus, index, encoder, and comparison functions."""

    corpus = _make_corpus()
    loaded = _make_loaded_faiss(corpus)

    calls = {
        "corpus": [],
        "index": [],
        "encoder": [],
        "comparisons": [],
    }

    def fake_load_corpus(scope):
        calls["corpus"].append(scope)
        return corpus

    def fake_load_faiss_index(directory, corpus_arg):
        calls["index"].append((directory, corpus_arg))
        return loaded

    class FakeEncoder:
        def __init__(self, config):
            calls["encoder"].append(config)

        def encode_queries(self, texts):
            calls["questions"] = list(texts)

            vectors = np.zeros(
                (len(texts), DIMENSION),
                dtype=np.float32,
            )
            vectors[:, 0] = 1.0
            return vectors

    def fake_compare_backends(
        corpus_arg,
        loaded_faiss,
        query_vectors,
    ):
        calls["comparisons"].append(query_vectors.copy())

        return {
            "query_count": int(query_vectors.shape[0]),
            "passed": comparison_passed,
            "largest_absolute_score_difference": 0.0,
            "full_ranking_agreement": {
                "count": int(query_vectors.shape[0]),
                "rate": 1.0,
            },
        }

    monkeypatch.setattr(comparison, "load_corpus", fake_load_corpus)
    monkeypatch.setattr(
        comparison,
        "load_faiss_index",
        fake_load_faiss_index,
    )
    monkeypatch.setattr(comparison, "E5Encoder", FakeEncoder)
    monkeypatch.setattr(
        comparison,
        "compare_backends",
        fake_compare_backends,
    )

    return calls, corpus


def test_cli_missing_index_returns_nonzero(
    monkeypatch,
    capsys,
):
    """A missing persisted index must fail without loading the model."""

    corpus = _make_corpus()
    encoder_calls = []

    monkeypatch.setattr(
        comparison,
        "load_corpus",
        lambda scope: corpus,
    )

    def missing_index(directory, corpus_arg):
        raise FileNotFoundError(
            "Required FAISS file is missing: index.faiss"
        )

    monkeypatch.setattr(
        comparison,
        "load_faiss_index",
        missing_index,
    )

    class UnexpectedEncoder:
        def __init__(self, config):
            encoder_calls.append(config)

    monkeypatch.setattr(
        comparison,
        "E5Encoder",
        UnexpectedEncoder,
    )

    exit_code = comparison.main(["--scope", "public"])

    captured = capsys.readouterr()

    assert exit_code != 0
    assert "Required FAISS file is missing" in captured.err
    assert encoder_calls == []


def test_cli_returns_nonzero_when_any_query_set_fails(
    monkeypatch,
    tmp_path,
):
    """A failed comparison must make the CLI return a non-zero code."""

    calls, _ = _install_cli_stubs(
        monkeypatch,
        comparison_passed=False,
    )

    monkeypatch.setattr(
        comparison,
        "PROJECT_ROOT",
        tmp_path,
    )

    exit_code = comparison.main(["--scope", "public"])

    report_path = (
        tmp_path
        / "artifacts"
        / "diagnostics"
        / "stage3_7_public.json"
    )

    assert exit_code == 1
    assert report_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["overall_passed"] is False
    assert len(calls["comparisons"]) == 3


def test_cli_report_has_no_chunk_ids_or_document_text(
    monkeypatch,
    tmp_path,
):
    """The saved report must contain aggregate data only."""

    calls, corpus = _install_cli_stubs(
        monkeypatch,
        comparison_passed=True,
    )

    report_path = tmp_path / "diagnostics" / "report.json"

    report = comparison.run_evaluation(
        "public",
        report_path=report_path,
    )

    serialized = report_path.read_text(encoding="utf-8")

    assert report["overall_passed"] is True
    assert len(calls["comparisons"]) == 3

    assert (
        report["query_sets"]["stored_corpus_vectors"]["query_count"]
        == len(corpus.chunk_ids)
    )

    assert (
        report["query_sets"]["random_unit_vectors"]["query_count"]
        == comparison.RANDOM_QUERY_COUNT
    )

    assert (
        report["query_sets"][
            "generic_english_hindi_questions"
        ]["query_count"]
        == 10
    )

    assert report["random_seed"] == 42

    for chunk_id in CHUNK_IDS:
        assert chunk_id not in serialized

    assert PRIVATE_TEXT not in serialized
    assert "chunk_id" not in serialized
    assert "document_id" not in serialized

    assert "How can people build healthy daily habits?" not in serialized
    assert "लोग स्वस्थ दैनिक आदतें कैसे बना सकते हैं?" not in serialized

    assert calls["corpus"] == ["public"]
    assert len(calls["index"]) == 1
    assert len(calls["encoder"]) == 1

    random_vectors = calls["comparisons"][1]

    assert random_vectors.shape == (1000, DIMENSION)
    assert random_vectors.dtype == np.float32

    norms = np.linalg.norm(random_vectors, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)

    assert calls["questions"] == [
        *comparison.ENGLISH_QUESTIONS,
        *comparison.HINDI_QUESTIONS,
    ]
