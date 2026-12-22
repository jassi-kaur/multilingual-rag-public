from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from multilingual_rag.ingestion.chunk_identity import generate_chunk_id

METADATA_SCHEMA_VERSION = "1.0"


class StrictMetadataModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
    )


class ProvenanceMetadata(StrictMetadataModel):
    source_origin: str = "unknown"
    license: str = "unknown"
    citation: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    source_url: str | None = None
    license_url: str | None = None
    download_date: str | None = None


class ExtractionConfig(StrictMetadataModel):
    sort: bool
    pymupdf_version: str
    mupdf_version: str
    cleaning_pipeline_version: str
    cleaning_policy_version: str


class ChunkingConfig(StrictMetadataModel):
    chunker_version: str
    tokenizer_name: str
    max_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)
    prefix: str
    snap_to_whitespace: bool


class PageDiagnostics(StrictMetadataModel):
    classification: Literal["TEXT", "IMAGE-ONLY", "BLANK"]
    character_count: int = Field(ge=0)
    low_text: bool
    contains_images: bool
    ocr_candidate: bool
    review_recommended: bool

    @model_validator(mode="after")
    def validate_diagnostic_consistency(self):
        if self.classification == "TEXT" and self.character_count == 0:
            raise ValueError(
                "TEXT classification requires a positive character count"
            )

        if self.classification == "IMAGE-ONLY":
            if self.character_count != 0 or not self.contains_images:
                raise ValueError(
                    "IMAGE-ONLY requires zero characters and images"
                )

        if self.classification == "BLANK":
            if self.character_count != 0 or self.contains_images:
                raise ValueError(
                    "BLANK requires zero characters and no images"
                )

        expected_ocr_candidate = (
            self.character_count == 0 and self.contains_images
        )

        if self.ocr_candidate != expected_ocr_candidate:
            raise ValueError(
                "ocr_candidate must match page text and image evidence"
            )

        expected_review_recommended = (
            self.low_text
            or self.classification in {"IMAGE-ONLY", "BLANK"}
        )

        if self.review_recommended != expected_review_recommended:
            raise ValueError(
                "review_recommended must match page diagnostic evidence"
            )

        return self


class DocumentMetadata(StrictMetadataModel):
    metadata_schema_version: Literal["1.0"] = METADATA_SCHEMA_VERSION
    document_id: str = Field(pattern=r"^doc_[0-9a-f]{64}$")
    source: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(gt=0)

    document_metadata: dict[str, str | None]
    provenance: ProvenanceMetadata
    extraction_config: ExtractionConfig
    chunking_config: ChunkingConfig

    chunk_count: int = Field(ge=0)
    pages_with_chunks: int = Field(ge=0)
    empty_pages: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_document_consistency(self):
        if self.document_id != f"doc_{self.sha256}":
            raise ValueError(
                "document_id must match the document SHA-256"
            )

        if self.pages_with_chunks + self.empty_pages != self.page_count:
            raise ValueError(
                "pages_with_chunks + empty_pages must equal page_count"
            )

        return self


class ChunkMetadata(StrictMetadataModel):
    metadata_schema_version: Literal["1.0"] = METADATA_SCHEMA_VERSION
    chunk_id: str = Field(pattern=r"^chunk_[0-9a-f]{64}$")
    document_id: str = Field(pattern=r"^doc_[0-9a-f]{64}$")
    source: str = Field(min_length=1)
    page_number: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    page_diagnostics: PageDiagnostics

    @model_validator(mode="after")
    def validate_character_offsets(self):
        if self.end_char <= self.start_char:
            raise ValueError(
                "end_char must be greater than start_char"
            )

        if self.end_char - self.start_char != len(self.text):
            raise ValueError(
                "chunk offset length must match text length"
            )

        expected_chunk_id = generate_chunk_id(
            self.document_id,
            {
                "page_number": self.page_number,
                "chunk_index": self.chunk_index,
                "start_char": self.start_char,
                "end_char": self.end_char,
                "text": self.text,
            },
        )

        if self.chunk_id != expected_chunk_id:
            raise ValueError(
                "chunk_id does not match chunk identity fields"
            )

        return self