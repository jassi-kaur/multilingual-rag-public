import json
import uuid
import shutil
import pytest
from pathlib import Path
import pymupdf
import multilingual_rag.ingestion.manifest as manifest_module

from multilingual_rag.ingestion.manifest import (
    build_corpus_manifest,
    build_document_record,
    load_corpus_sources,
    merge_provenance,
)

def test_load_corpus_sources_returns_config(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    expected = {
        'doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa': {
            "source_origin": "Test corpus",
            "license": "MIT",
        }
    }

    config_path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    result = load_corpus_sources(config_path)

    assert result == expected

def test_load_corpus_sources_preserves_empty_values(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    expected = {
        'doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa': {
            "source_origin": "",
            "license": "",
        }
    }

    config_path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    result = load_corpus_sources(config_path)

    assert result == expected

def test_load_corpus_sources_preserves_extra_fields(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    expected = {
        'doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa': {
            "source_origin": "Test corpus",
            "license": "MIT",
            "notes": "Added for testing",
        }
    }

    config_path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    result = load_corpus_sources(config_path)

    assert result == expected

def test_load_corpus_sources_rejects_non_dict_root(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    config_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a JSON object"):
        load_corpus_sources(config_path)

def test_load_corpus_sources_rejects_non_dict_entry(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    config_path.write_text(
        json.dumps({"doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "invalid entry"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a JSON object"):
        load_corpus_sources(config_path)

@pytest.mark.parametrize(
    "field",
    [
        "source_origin",
        "license",
        "citation",
        "doi",
        "pmcid",
        "source_url",
        "license_url",
        "download_date",
    ],
)
@pytest.mark.parametrize("invalid_value", [123, [], True, {"nested": "value"}])
def test_load_corpus_sources_rejects_invalid_field_types(
    tmp_path,
    field,
    invalid_value,
):
    config_path = tmp_path / "corpus_sources.json"
    config_path.write_text(
        json.dumps({"doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": {field: invalid_value}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a string"):
        load_corpus_sources(config_path)

def test_load_corpus_sources_raises_error_for_invalid_json(tmp_path):
    config_path = tmp_path / "corpus_sources.json"
    config_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        load_corpus_sources(config_path)



def test_merge_provenance_uses_supplied_values():
    record = {
        "document_id": "doc_test",
        "filename": "sample.pdf",
        "source_origin": "unknown",
        "license": "unknown",
        "status": "catalogued",
    }
    source_info = {
        "source_origin": "Project corpus sample",
        "license": "MIT",
    }

    result = merge_provenance(record, source_info)

    assert result["source_origin"] == "Project corpus sample"
    assert result["license"] == "MIT"
    assert result["document_id"] == "doc_test"
    assert result["filename"] == "sample.pdf"
    assert result["status"] == "catalogued"

def test_merge_provenance_defaults_missing_values_to_unknown():
    record = {
        "document_id": "doc_test",
        "filename": "sample.pdf",
        "status": "catalogued",
    }

    result = merge_provenance(record)

    assert result["source_origin"] == "unknown"
    assert result["license"] == "unknown"
    assert result["document_id"] == "doc_test"
    assert result["filename"] == "sample.pdf"

def test_merge_provenance_normalizes_empty_values():
    record = {
        "document_id": "doc_test",
        "filename": "sample.pdf",
    }
    source_info = {
        "source_origin": "",
        "license": "",
    }

    result = merge_provenance(record, source_info)

    assert result["source_origin"] == "unknown"
    assert result["license"] == "unknown"

def test_build_document_record_merges_provenance():
    project_root = Path(__file__).resolve().parents[1]
    test_root = project_root / f".manifest-test-{uuid.uuid4().hex}"

    try:
        test_root.mkdir()
        pdf_path = test_root / "synthetic_report.pdf"

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Temporary manifest test document.")
        pdf.save(pdf_path)
        pdf.close()

        source_info = {
            "source_origin": "Test corpus",
            "license": "MIT",
        }

        record = build_document_record(pdf_path, source_info)

        assert record["filename"] == "synthetic_report.pdf"
        assert record["source_origin"] == "Test corpus"
        assert record["license"] == "MIT"
        assert record["status"] == "catalogued"
    finally:
        shutil.rmtree(test_root, ignore_errors=True)


def test_build_document_record_defaults_missing_provenance():
    project_root = Path(__file__).resolve().parents[1]
    test_root = project_root / f".manifest-test-{uuid.uuid4().hex}"

    try:
        test_root.mkdir()
        pdf_path = test_root / "synthetic_report.pdf"

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Temporary manifest test document.")
        pdf.save(pdf_path)
        pdf.close()

        record = build_document_record(pdf_path)

        assert record["source_origin"] == "unknown"
        assert record["license"] == "unknown"
        assert record["status"] == "catalogued"
    finally:
        shutil.rmtree(test_root, ignore_errors=True)


def test_build_corpus_manifest_raises_error_for_missing_directory(tmp_path):
    documents_dir = tmp_path / "missing_documents"
    sources_path = tmp_path / "corpus_sources.json"

    sources_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Corpus directory does not exist"):
        build_corpus_manifest(documents_dir, sources_path)


def test_build_corpus_manifest_raises_error_for_file_instead_of_directory(
    tmp_path,
):
    documents_path = tmp_path / "documents.txt"
    sources_path = tmp_path / "corpus_sources.json"

    documents_path.write_text("not a directory", encoding="utf-8")
    sources_path.write_text("{}", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="Corpus path is not a directory"):
        build_corpus_manifest(documents_path, sources_path)


def test_build_corpus_manifest_raises_error_for_empty_directory(tmp_path):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()
    sources_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="No PDF files found"):
        build_corpus_manifest(documents_dir, sources_path)


def test_build_corpus_manifest_detects_duplicate_pdf_content(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()

    pdf_path_1 = documents_dir / "sample_a.pdf"
    pdf_path_2 = documents_dir / "sample_b.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Identical test content")
        document.save(pdf_path_1)

    pdf_path_2.write_bytes(pdf_path_1.read_bytes())

    sources_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate PDF content detected",
    ):
        build_corpus_manifest(documents_dir, sources_path)

def test_build_corpus_manifest_defaults_missing_provenance(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()

    pdf_path = documents_dir / "sample.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    sources_path.write_text(
        json.dumps({}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    records = build_corpus_manifest(
        documents_dir,
        sources_path,
    )

    assert len(records) == 1
    assert records[0]["filename"] == "sample.pdf"
    assert records[0]["source_origin"] == "unknown"
    assert records[0]["license"] == "unknown"

def test_build_corpus_manifest_returns_deterministic_order(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()

    filenames = ["zebra.pdf", "Alpha.pdf", "middle.pdf"]

    for filename in filenames:
        pdf_path = documents_dir / filename

        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), filename)
            document.save(pdf_path)

    sources_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    records = build_corpus_manifest(
        documents_dir,
        sources_path,
    )

    assert [record["filename"] for record in records] == [
        "Alpha.pdf",
        "middle.pdf",
        "zebra.pdf",
    ]

def test_build_corpus_manifest_contains_expected_record_fields(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()

    pdf_path = documents_dir / "sample.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    sources_path.write_text(
        json.dumps({}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    records = build_corpus_manifest(
        documents_dir,
        sources_path,
    )

    expected_fields = {
        "document_id",
        "filename",
        "path",
        "sha256",
        "file_size_bytes",
        "page_count",
        "metadata",
        "status",
        "source_origin",
        "license",
    }

    assert len(records) == 1
    assert set(records[0].keys()) == expected_fields

def test_build_corpus_manifest_propagates_document_record_failure(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()
    (documents_dir / "broken.pdf").write_bytes(b"placeholder")
    sources_path.write_text("{}", encoding="utf-8")

    def fail_to_build_record(path, source_info=None):
        raise RuntimeError("Simulated document processing failure")

    monkeypatch.setattr(
        manifest_module,
        "build_document_record",
        fail_to_build_record,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated document processing failure",
    ):
        build_corpus_manifest(documents_dir, sources_path)

def test_write_corpus_manifest_writes_valid_json(tmp_path):
    records = [
        {
            "document_id": "doc_test123",
            "filename": "sample.pdf",
            "status": "catalogued",
        }
    ]
    output_path = tmp_path / "corpus_manifest.json"

    manifest_module.write_corpus_manifest(records, output_path)

    written_data = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert written_data == records

def test_write_corpus_manifest_preserves_existing_file_on_failure(
    tmp_path,
):
    output_path = tmp_path / "corpus_manifest.json"
    original_content = '{"original": true}\n'
    output_path.write_text(original_content, encoding="utf-8")

    records = [{"invalid": object()}]

    with pytest.raises(TypeError):
        manifest_module.write_corpus_manifest(
            records,
            output_path,
        )

    assert output_path.read_text(encoding="utf-8") == original_content

    temporary_files = list(
        tmp_path.glob("tmp*")
    )
    assert temporary_files == []

def test_extract_pdf_metadata_excludes_author(tmp_path):
    pdf_path = tmp_path / "metadata_sample.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.set_metadata({
            "title": "Public Test Title",
            "author": "Private Test Author",
        })
        document.save(pdf_path)

    metadata = manifest_module.extract_pdf_metadata(pdf_path)

    assert "author" not in metadata
    assert metadata["title"] == "Public Test Title"

def test_merge_provenance_preserves_optional_attribution_fields():
    record = {
        "document_id": "doc_test",
        "filename": "sample.pdf",
        "status": "catalogued",
    }
    optional_provenance = {
        "citation": "Test article citation",
        "doi": "10.1234/example",
        "pmcid": "PMC123456",
        "source_url": "https://example.com/article",
        "license_url": "https://creativecommons.org/licenses/by/2.0/",
        "download_date": "2026-11-27",
    }
    source_info = {
        "source_origin": "Publisher PDF",
        "license": "CC BY 2.0",
        **optional_provenance,
    }

    result = merge_provenance(record, source_info)

    assert result["source_origin"] == "Publisher PDF"
    assert result["license"] == "CC BY 2.0"

    for field, expected_value in optional_provenance.items():
        assert result[field] == expected_value


def test_merge_provenance_omits_missing_optional_fields():
    record = {
        "document_id": "doc_test",
        "filename": "sample.pdf",
    }

    result = merge_provenance(record)

    optional_fields = {
        "citation",
        "doi",
        "pmcid",
        "source_url",
        "license_url",
        "download_date",
    }

    assert optional_fields.isdisjoint(result)


def test_build_corpus_manifest_preserves_optional_provenance(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()

    pdf_path = documents_dir / "sample.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    source_info = {
        "source_origin": "Publisher PDF",
        "license": "CC BY 2.0",
        "citation": "Test article citation",
        "doi": "10.1234/example",
        "pmcid": "PMC123456",
        "source_url": "https://example.com/article",
        "license_url": "https://creativecommons.org/licenses/by/2.0/",
        "download_date": "2026-11-27",
    }

    document_id = manifest_module.generate_document_id(
        manifest_module.compute_sha256(pdf_path)
    )

    sources_path.write_text(
        json.dumps({document_id: source_info}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    records = build_corpus_manifest(
        documents_dir,
        sources_path,
    )

    assert len(records) == 1

    for field, expected_value in source_info.items():
        assert records[0][field] == expected_value


def test_build_corpus_manifest_preserves_provenance_after_pdf_rename(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()
    pdf_path = documents_dir / "renamed_paper.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    document_id = manifest_module.generate_document_id(
        manifest_module.compute_sha256(pdf_path)
    )

    sources_path.write_text(
        json.dumps({
            document_id: {
                "source_origin": "Publisher PDF",
                "license": "CC BY 2.0",
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    records = build_corpus_manifest(documents_dir, sources_path)

    assert len(records) == 1
    assert records[0]["filename"] == "renamed_paper.pdf"
    assert records[0]["document_id"] == document_id
    assert records[0]["source_origin"] == "Publisher PDF"
    assert records[0]["license"] == "CC BY 2.0"


def test_build_corpus_manifest_rejects_orphan_document_id(
    tmp_path,
    monkeypatch,
):
    documents_dir = tmp_path / "documents"
    sources_path = tmp_path / "corpus_sources.json"

    documents_dir.mkdir()
    pdf_path = documents_dir / "sample.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    orphan_id = "doc_" + "0" * 64
    actual_id = manifest_module.generate_document_id(
        manifest_module.compute_sha256(pdf_path)
    )
    assert orphan_id != actual_id

    sources_path.write_text(
        json.dumps({
            orphan_id: {
                "source_origin": "Orphan source",
                "license": "MIT",
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        manifest_module,
        "normalize_project_path",
        lambda path, project_root=None: Path(path).name,
    )

    with pytest.raises(
        ValueError,
        match="Provenance entries do not match any document ID in the corpus",
    ):
        build_corpus_manifest(documents_dir, sources_path)


@pytest.mark.parametrize(
    "invalid_id",
    [
        "sample.pdf",
        "doc_test",
        "doc_" + "A" * 64,
        "doc_" + "g" * 64,
        "doc_" + "0" * 63,
    ],
)
def test_load_corpus_sources_rejects_invalid_document_ids(
    tmp_path,
    invalid_id,
):
    config_path = tmp_path / "corpus_sources.json"
    config_path.write_text(
        json.dumps({invalid_id: {}}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid provenance document ID",
    ):
        load_corpus_sources(config_path)
