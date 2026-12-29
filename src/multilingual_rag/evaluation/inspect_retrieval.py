
"""Inspect Hindi and English retrieval against the public corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.encoder import E5Encoder
from multilingual_rag.retrieval.corpus import load_corpus
from multilingual_rag.retrieval.search import search_corpus


PROJECT_ROOT = Path(__file__).resolve().parents[3]

REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "diagnostics"
    / "stage3_8_public.txt"
)

TOP_K_LEVELS = (1, 3, 5)


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Load and strictly validate the question JSON file."""

    path = Path(path)

    try:
        with path.open("r", encoding="utf-8") as file:
            questions = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid questions JSON: {exc}"
        ) from exc

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Questions file must contain a non-empty JSON list"
        )

    validated = []
    seen_ids = set()

    for index, question in enumerate(questions):
        prefix = f"Question at index {index}"

        if not isinstance(question, dict):
            raise ValueError(f"{prefix} must be a JSON object")

        required_fields = {"id", "hi", "en", "pages"}

        if set(question) != required_fields:
            raise ValueError(
                f"{prefix} must contain exactly: "
                "id, hi, en, pages"
            )

        question_id = question["id"]

        if (
            not isinstance(question_id, str)
            or not question_id.strip()
        ):
            raise ValueError(
                f"{prefix} id must be a non-empty string"
            )

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate question id: {question_id}"
            )

        seen_ids.add(question_id)

        for field in ("hi", "en"):
            value = question[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{prefix} {field} must be a "
                    "non-empty string"
                )

        pages = question["pages"]

        if not isinstance(pages, list) or not pages:
            raise ValueError(
                f"{prefix} pages must be a non-empty list"
            )

        if any(
            not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
            for page in pages
        ):
            raise ValueError(
                f"{prefix} pages must contain positive integers"
            )

        if len(set(pages)) != len(pages):
            raise ValueError(
                f"{prefix} pages must not contain duplicates"
            )

        validated.append(
            {
                "id": question_id,
                "hi": question["hi"],
                "en": question["en"],
                "pages": list(pages),
            }
        )

    return validated


def _inspect_language(
    questions: list[dict[str, Any]],
    texts: list[str],
    embeddings: Any,
    corpus: Any,
    k: int,
) -> list[dict[str, Any]]:
    """Retrieve and inspect every query for one language."""

    inspected = []

    for index, question in enumerate(questions):
        query_embedding = embeddings[index:index + 1]

        results = search_corpus(
            corpus=corpus,
            query_embedding=query_embedding,
            k=k,
        )

        expected_pages = set(question["pages"])

        expected_rank = next(
            (
                result.rank
                for result in results
                if result.page_number in expected_pages
            ),
            None,
        )

        inspected.append(
            {
                "id": question["id"],
                "query": texts[index],
                "expected_pages": question["pages"],
                "expected_rank": expected_rank,
                "results": results[:5],
            }
        )

    return inspected


def inspect_questions(
    questions: list[dict[str, Any]],
    corpus: Any,
    encoder: Any,
) -> dict[str, Any]:
    """Run Hindi and English retrieval against a public corpus."""

    if corpus.scope != "public":
        raise ValueError(
            "Stage 3.8 only permits the public corpus"
        )

    corpus_size = int(corpus.vectors.shape[0])

    if corpus_size <= 0:
        raise ValueError("Public corpus must not be empty")

    hindi_texts = [
        question["hi"] for question in questions
    ]

    english_texts = [
        question["en"] for question in questions
    ]

    # Encode each language as a batch.
    hindi_embeddings = encoder.encode_queries(hindi_texts)
    english_embeddings = encoder.encode_queries(english_texts)

    hindi_results = _inspect_language(
        questions=questions,
        texts=hindi_texts,
        embeddings=hindi_embeddings,
        corpus=corpus,
        k=corpus_size,
    )

    english_results = _inspect_language(
        questions=questions,
        texts=english_texts,
        embeddings=english_embeddings,
        corpus=corpus,
        k=corpus_size,
    )

    return {
        "scope": "public",
        "corpus_size": corpus_size,
        "question_count": len(questions),
        "hindi": hindi_results,
        "english": english_results,
    }


def _calculate_summary(
    results: list[dict[str, Any]],
) -> dict[int, int]:
    """Count questions with an expected page in top K."""

    summary = {}

    for k in TOP_K_LEVELS:
        summary[k] = sum(
            result["expected_rank"] is not None
            and result["expected_rank"] <= k
            for result in results
        )

    return summary


def format_summary(report: dict[str, Any]) -> str:
    """Format the concise console summary."""

    lines = [
        "Stage 3.8 — Hindi-to-English Retrieval",
        "Scope: public",
        f"Questions: {report['question_count']}",
        "",
        "Expected-page matches:",
        "",
        f"{'Language':<12} {'Top 1':>8} {'Top 3':>8} {'Top 5':>8}",
        "-" * 40,
    ]

    for language, label in (
        ("hindi", "Hindi"),
        ("english", "English"),
    ):
        summary = _calculate_summary(report[language])

        lines.append(
            f"{label:<12} "
            f"{summary[1]:>8} "
            f"{summary[3]:>8} "
            f"{summary[5]:>8}"
        )

    return "\n".join(lines)


def format_report(report: dict[str, Any]) -> str:
    """Format the complete human-readable retrieval report."""

    lines = [
        "STAGE 3.8: HINDI-TO-ENGLISH RETRIEVAL INSPECTION",
        "=" * 65,
        "",
        "Scope: PUBLIC ONLY",
        f"Corpus vectors: {report['corpus_size']}",
        f"Questions: {report['question_count']}",
        "",
        "IMPORTANT INTERPRETATION NOTE",
        "-" * 65,
        (
            "A page match is a rough proxy for retrieval success, "
            "not evidence coverage."
        ),
        (
            "A retrieved chunk on an expected page does not prove "
            "that it contains sufficient evidence to answer the "
            "question."
        ),
        "",
        format_summary(report),
        "",
    ]

    for language, label in (
        ("hindi", "HINDI"),
        ("english", "ENGLISH"),
    ):
        lines.extend([
            "",
            "=" * 65,
            f"{label} RETRIEVAL RESULTS",
            "=" * 65,
        ])

        for item in report[language]:
            rank = item["expected_rank"]

            rank_text = (
                str(rank) if rank is not None else "NOT FOUND"
            )

            lines.extend([
                "",
                f"Question ID: {item['id']}",
                f"Query: {item['query']}",
                f"Expected pages: {item['expected_pages']}",
                f"First expected-page rank: {rank_text}",
                "",
                "Top 5 results:",
            ])

            if not item["results"]:
                lines.append("  No results returned.")
                continue

            for result in item["results"]:
                preview = result.text[:150]

                lines.extend([
                    f"  Rank: {result.rank}",
                    f"  Page: {result.page_number}",
                    f"  Score: {result.score:.8f}",
                    f"  Text: {preview}",
                    "",
                ])

    return "\n".join(lines) + "\n"


def run_inspection(
    questions_path: str | Path,
    report_path: str | Path = REPORT_PATH,
) -> dict[str, Any]:
    """Load public resources, inspect retrieval, and write report."""

    questions = load_questions(questions_path)

    # Explicitly load only public-scope resources.
    corpus = load_corpus("public")

    encoder = E5Encoder(E5Config())

    report = inspect_questions(
        questions=questions,
        corpus=corpus,
        encoder=encoder,
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        format_report(report),
        encoding="utf-8",
        newline="\n",
    )

    return report


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description=(
            "Inspect Hindi and English retrieval "
            "against the public corpus."
        )
    )

    parser.add_argument(
        "--questions",
        required=True,
        help="Path to the UTF-8 JSON question list",
    )

    args = parser.parse_args(argv)

    report = run_inspection(args.questions)

    # Only the summary is printed to the console.
    print(format_summary(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
