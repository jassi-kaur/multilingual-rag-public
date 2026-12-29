
"""Synthetic tests for Stage 3.8 retrieval inspection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from multilingual_rag.evaluation import inspect_retrieval as inspection


def _valid_question():
    return {
        "id": "Q1",
        "hi": "टेक्स्ट एक्सट्रैक्शन क्या होता है?",
        "en": "What is text extraction?",
        "pages": [1, 2],
    }


def _write_questions(tmp_path, questions):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(questions, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_load_questions_accepts_valid_utf8_json(tmp_path):
    path = _write_questions(
        tmp_path,
        [_valid_question()],
    )

    questions = inspection.load_questions(path)

    assert len(questions) == 1
    assert questions[0]["id"] == "Q1"
    assert questions[0]["hi"] == "टेक्स्ट एक्सट्रैक्शन क्या होता है?"
    assert questions[0]["pages"] == [1, 2]


def test_load_questions_rejects_empty_list(tmp_path):
    path = _write_questions(tmp_path, [])

    with pytest.raises(ValueError, match="non-empty JSON list"):
        inspection.load_questions(path)


def test_load_questions_rejects_duplicate_ids(tmp_path):
    question = _valid_question()
    path = _write_questions(
        tmp_path,
        [question, question],
    )

    with pytest.raises(ValueError, match="Duplicate question id"):
        inspection.load_questions(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", ""),
        ("hi", " "),
        ("en", ""),
        ("pages", []),
        ("pages", [0]),
        ("pages", [-1]),
        ("pages", [True]),
        ("pages", ["1"]),
        ("pages", [1, 1]),
    ],
)
def test_load_questions_rejects_invalid_fields(
    tmp_path,
    field,
    value,
):
    question = _valid_question()
    question[field] = value

    path = _write_questions(tmp_path, [question])

    with pytest.raises(ValueError):
        inspection.load_questions(path)


def test_load_questions_rejects_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid questions JSON"):
        inspection.load_questions(path)


def test_load_questions_rejects_extra_fields(tmp_path):
    question = _valid_question()
    question["extra"] = "unexpected"

    path = _write_questions(tmp_path, [question])

    with pytest.raises(ValueError, match="exactly"):
        inspection.load_questions(path)


def test_inspect_questions_uses_public_corpus_and_full_k(
    monkeypatch,
):
    question = _valid_question()

    corpus = SimpleNamespace(
        scope="public",
        vectors=np.zeros((4, 384), dtype=np.float32),
    )

    class StubEncoder:
        def encode_queries(self, texts):
            assert len(texts) == 1
            return np.ones((1, 384), dtype=np.float32)

    calls = []

    hindi_pages = [3, 1, 2, 4]
    english_pages = [2, 3, 1, 4]

    def stub_search_corpus(corpus, query_embedding, k):
        calls.append(k)

        pages = (
            hindi_pages
            if len(calls) == 1
            else english_pages
        )

        return [
            SimpleNamespace(
                rank=rank,
                page_number=page,
                score=1.0 / rank,
                text=f"Synthetic public result text {rank} " * 10,
            )
            for rank, page in enumerate(pages, start=1)
        ]

    monkeypatch.setattr(
        inspection,
        "search_corpus",
        stub_search_corpus,
    )

    report = inspection.inspect_questions(
        questions=[question],
        corpus=corpus,
        encoder=StubEncoder(),
    )

    assert calls == [4, 4]

    assert report["scope"] == "public"
    assert report["corpus_size"] == 4

    assert report["hindi"][0]["expected_rank"] == 2
    assert report["english"][0]["expected_rank"] == 1

    assert len(report["hindi"][0]["results"]) == 4
    assert len(report["english"][0]["results"]) == 4


def test_inspect_questions_rejects_non_public_scope():
    corpus = SimpleNamespace(
        scope="full",
        vectors=np.zeros((4, 384), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="public corpus"):
        inspection.inspect_questions(
            questions=[_valid_question()],
            corpus=corpus,
            encoder=None,
        )


def test_summary_counts_expected_page_ranks():
    results = [
        {"expected_rank": 1},
        {"expected_rank": 2},
        {"expected_rank": 5},
        {"expected_rank": None},
    ]

    summary = inspection._calculate_summary(results)

    assert summary == {
        1: 1,
        3: 2,
        5: 3,
    }


def test_report_includes_proxy_warning_and_top_results():
    result = SimpleNamespace(
        rank=1,
        page_number=2,
        score=0.91234567,
        text="A" * 200,
    )

    report_data = {
        "scope": "public",
        "corpus_size": 1,
        "question_count": 1,
        "hindi": [
            {
                "id": "Q1",
                "query": "हिंदी प्रश्न",
                "expected_pages": [2],
                "expected_rank": 1,
                "results": [result],
            }
        ],
        "english": [
            {
                "id": "Q1",
                "query": "English question",
                "expected_pages": [2],
                "expected_rank": 1,
                "results": [result],
            }
        ],
    }

    text = inspection.format_report(report_data)

    assert "PUBLIC ONLY" in text
    assert "rough proxy" in text
    assert "not evidence coverage" in text
    assert "Rank: 1" in text
    assert "Page: 2" in text
    assert "Score: 0.91234567" in text
    assert "A" * 150 in text
    assert "A" * 151 not in text


def test_run_inspection_writes_utf8_report(
    tmp_path,
    monkeypatch,
):
    question = _valid_question()
    questions_path = _write_questions(tmp_path, [question])

    corpus = SimpleNamespace(
        scope="public",
        vectors=np.zeros((2, 384), dtype=np.float32),
    )

    class StubEncoder:
        def __init__(self, config):
            self.config = config

        def encode_queries(self, texts):
            return np.ones(
                (len(texts), 384),
                dtype=np.float32,
            )

    def stub_search_corpus(corpus, query_embedding, k):
        return [
            SimpleNamespace(
                rank=1,
                page_number=1,
                score=0.9,
                text="Synthetic result text",
            ),
            SimpleNamespace(
                rank=2,
                page_number=2,
                score=0.8,
                text="Another synthetic result",
            ),
        ]

    monkeypatch.setattr(
        inspection,
        "load_corpus",
        lambda scope: corpus,
    )
    monkeypatch.setattr(
        inspection,
        "E5Encoder",
        StubEncoder,
    )
    monkeypatch.setattr(
        inspection,
        "search_corpus",
        stub_search_corpus,
    )

    report_path = tmp_path / "diagnostics" / "report.txt"

    report = inspection.run_inspection(
        questions_path,
        report_path,
    )

    assert report["scope"] == "public"
    assert report_path.is_file()

    raw = report_path.read_bytes()

    assert not raw.startswith(b"\xef\xbb\xbf")

    content = raw.decode("utf-8")

    assert "Stage 3.8" in content
    assert "टेक्स्ट एक्सट्रैक्शन" in content
    assert "What is text extraction?" in content
    assert "rough proxy" in content


def test_main_prints_only_summary(monkeypatch, capsys):
    report = {
        "scope": "public",
        "corpus_size": 2,
        "question_count": 1,
        "hindi": [{"expected_rank": 1}],
        "english": [{"expected_rank": 2}],
    }

    monkeypatch.setattr(
        inspection,
        "run_inspection",
        lambda path: report,
    )

    exit_code = inspection.main(
        ["--questions", "questions.json"]
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Hindi" in captured.out
    assert "English" in captured.out
    assert "Top 1" in captured.out
    assert "Text:" not in captured.out
    assert captured.err == ""
