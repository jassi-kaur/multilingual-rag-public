import pymupdf
from pathlib import Path

import pytest

from multilingual_rag.ingestion.page_diagnostics import diagnose_page


class MockPage:
    def __init__(self, text="", images=None):
        self.text = text
        self.images = images or []

    def get_text(self, mode):
        return self.text

    def get_image_info(self):
        return self.images


def test_normal_text_page():
    page = MockPage(text="A" * 150)

    result = diagnose_page(page)

    assert result["classification"] == "TEXT"
    assert result["character_count"] == 150
    assert result["low_text"] is False
    assert result["contains_images"] is False
    assert result["ocr_candidate"] is False
    assert result["review_recommended"] is False


def test_low_text_page():
    page = MockPage(text="Short text")

    result = diagnose_page(page)

    assert result["classification"] == "TEXT"
    assert result["character_count"] == 10
    assert result["low_text"] is True
    assert result["review_recommended"] is True


def test_exact_threshold_page():
    page = MockPage(text="A" * 100)

    result = diagnose_page(page)

    assert result["classification"] == "TEXT"
    assert result["character_count"] == 100
    assert result["low_text"] is False
    assert result["review_recommended"] is False


def test_image_only_page():
    page = MockPage(images=[{"width": 100, "height": 100}])

    result = diagnose_page(page)

    assert result["classification"] == "IMAGE-ONLY"
    assert result["character_count"] == 0
    assert result["low_text"] is True
    assert result["contains_images"] is True
    assert result["ocr_candidate"] is True
    assert result["review_recommended"] is True


def test_blank_page():
    page = MockPage()

    result = diagnose_page(page)

    assert result["classification"] == "BLANK"
    assert result["character_count"] == 0
    assert result["contains_images"] is False
    assert result["ocr_candidate"] is False
    assert result["review_recommended"] is True


def test_custom_threshold():
    page = MockPage(text="A" * 50)

    result = diagnose_page(page, low_text_threshold=50)

    assert result["character_count"] == 50
    assert result["low_text"] is False
    assert result["review_recommended"] is False



def test_synthetic_scanned_pdf_diagnostics(synthetic_scanned_pdf):
    with pymupdf.open(synthetic_scanned_pdf) as document:
        assert len(document) == 3

        for page in document:
            result = diagnose_page(page)

            assert result["classification"] == "IMAGE-ONLY"
            assert result["character_count"] == 0
            assert result["contains_images"] is True
            assert result["ocr_candidate"] is True
            assert result["review_recommended"] is True


def test_negative_threshold_raises_error():
    page = MockPage(text="Some text")

    with pytest.raises(ValueError, match="non-negative"):
        diagnose_page(page, low_text_threshold=-1)