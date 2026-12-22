# Stage 7: Metadata and Provenance Policy

**Status:** Implementation verification complete
**Pipeline area:** PDF ingestion, document identity, chunk identity, metadata validation, and persistence
**Metadata schema version:** 1.0

## 1. Purpose and Scope

Stage 7 attaches validated identity, provenance, configuration, and page-diagnostic metadata to the documents and chunks produced by the earlier ingestion stages.

Its objectives are to:

- Give each PDF a deterministic identity based on its SHA-256 content hash.
- Give each chunk a deterministic identity based on its document and source coordinates.
- Preserve document provenance and extraction/chunking configuration.
- Attach page diagnostics to each chunk without changing the Stage 6 chunking output.
- Validate metadata records using strict Pydantic models.
- Persist document and chunk metadata as separate UTF-8 JSONL files.
- Support reproducible metadata validation and read-back.

Stage 7 does not modify PDF extraction, Stage 4 cleaning, or Stage 6 chunking behavior. It does not perform OCR, embedding generation, vector indexing, or retrieval.

## 2. Document Identity

The document identity is derived from the PDF's SHA-256 content hash.

Format:

`doc_<64-character-lowercase-sha256>`

The identity resolver:

- Requires the PDF file to exist.
- Computes its SHA-256 hash.
- Finds the corresponding manifest record.
- Checks the manifest hash and document ID against the computed identity.
- Rejects missing, ambiguous, or inconsistent manifest matches.

The identity is content-based rather than filename-based. Renaming a PDF without changing its bytes does not change its document ID.

Implementation: `ingestion/document_identity.py`

## 3. Chunk Identity

Each chunk receives a deterministic SHA-256-based ID.

Format:

`chunk_<64-character-lowercase-sha256>`

The canonical identity input includes:

- `document_id`
- `page_number`
- `chunk_index`
- `start_char`
- `end_char`
- `text`

This distinguishes chunks by document, page, position, and content. Token count and diagnostics are not identity inputs.

The chunk identity function validates required fields, positive one-based page numbers, nonnegative integer indices and offsets, valid character ranges, and nonempty text. Boolean values are not accepted as integer offsets or indices.

Implementation: `ingestion/chunk_identity.py`

## 4. Metadata Schema

The schema version is `1.0`.

All metadata models inherit strict validation settings:

- Unknown fields are forbidden.
- Type coercion is disabled.
- Models are immutable after validation.
- Invalid records are rejected rather than silently repaired.

### 4.1 ProvenanceMetadata

Stores:

| Field | Purpose |
|---|---|
| `source_origin` | Origin or source category |
| `license` | License identifier or `unknown` |
| `citation` | Human-readable citation |
| `doi` | DOI when available |
| `pmcid` | PubMed Central identifier when available |
| `source_url` | Source page URL |
| `license_url` | License reference URL |
| `download_date` | Recorded download date |

Unavailable provenance values remain optional or use `unknown` where appropriate. Unknown licenses are not inferred.

### 4.2 ExtractionConfig

Records:

- Extraction reading-order `sort` setting.
- PyMuPDF version.
- MuPDF version.
- Cleaning pipeline version.
- Cleaning policy version.

### 4.3 ChunkingConfig

Records:

- Chunker version.
- Tokenizer name.
- Maximum configured chunk token count.
- Overlap token count.
- Text prefix.
- Whitespace-snapping setting.

The recorded configuration describes the Stage 6 implementation used to create the chunks. Stage 7 does not alter that configuration.

### 4.4 PageDiagnostics

Each chunk carries diagnostics for its source page:

- Classification: `TEXT`, `IMAGE-ONLY`, or `BLANK`.
- Character count.
- Low-text flag.
- Image-presence flag.
- OCR-candidate flag.
- Review-recommended flag.

Validation checks consistency between classification, character count, image presence, OCR candidacy, and review recommendation.

These diagnostics do not perform OCR or assert that OCR has been completed.

### 4.5 DocumentMetadata

Stores:

- Schema version.
- Document ID and source path.
- SHA-256 hash.
- Page count.
- Extracted PDF metadata.
- Provenance.
- Extraction configuration.
- Chunking configuration.
- Chunk count.
- Pages containing chunks.
- Empty-page count.

Document-level validators check identity/hash consistency and page/chunk count relationships.

### 4.6 ChunkMetadata

Stores:

- Schema version.
- Chunk ID and document ID.
- Source path.
- One-based page number.
- Zero-based page-local chunk index.
- Start and end character offsets.
- Exact chunk text.
- Token count.
- Page diagnostics.

Validation checks that the character range is valid, the range length matches the text length, and the chunk ID matches the deterministic identity function.

## 5. Enrichment and Stage Boundaries

The enrichment function is:

`build_enriched_document(pdf_path, manifest_records, tokenizer_adapter, sort=False)`

It:

1. Resolves document identity against the saved corpus manifest.
2. Runs the existing PDF extraction pipeline.
3. Records extraction and cleaning configuration.
4. Records Stage 6 chunking configuration.
5. Calls the existing `chunk_page()` implementation for each extracted page.
6. Attaches validated page diagnostics to each resulting chunk.
7. Builds and validates document metadata.
8. Returns one document metadata record and its chunk metadata records.

The authoritative chunk text remains the Stage 4 `cleaned_text` representation used by Stage 6.

Stage 7 does not reconstruct chunk text from structural spans, join pages, change character offsets, or alter chunk boundaries.

## 6. JSONL Persistence

Metadata is stored in two separate UTF-8 JSONL files:

| File | Record layout |
|---|---|
| `documents.jsonl` | One document metadata object per line |
| `chunks.jsonl` | One chunk metadata object per line |

Output directory:

`datasets/processed/metadata/`

Serialization preserves Unicode characters and uses Pydantic JSON serialization. Each line represents one complete JSON object.

The storage module provides:

- Single-document writing.
- Multi-document corpus writing.
- Document metadata reading and validation.
- Chunk metadata reading and validation.
- Duplicate document ID rejection.
- Duplicate chunk ID rejection.
- Chunk-to-document ownership checks.
- Document chunk-count checks.
- Existing-file protection unless `overwrite=True` is explicitly supplied.

### 6.1 Write Safety

Each output file is written through a temporary file and replaced using `os.replace`.

The replacement is atomic per file on the same filesystem. The two-file output is not a single atomic transaction: if replacement of the second file fails after the first succeeds, the pair may be inconsistent.

The corpus writer does not overwrite existing JSONL files by default.

Implementation: `ingestion/metadata_storage.py`

## 7. Metadata Verification

Metadata verification checks the consistency of document and chunk records.

### 7.1 Validation Scope

The verification process checks:

- Document identity and content-hash consistency.
- Unique document and chunk identifiers.
- Document-to-chunk ownership.
- Page references and character offsets.
- Metadata schema constraints.
- Chunk counts and page coverage.
- Provenance and configuration consistency.

### 7.2 Per-Document Validation

Each document metadata record is validated against its associated chunk records.

Document-specific metadata and corpus-derived measurements are retained in local experiment records rather than this public methodology document.

### 7.3 Persistence and Read-Back

The persistence verification process checks:

- Valid UTF-8 JSONL serialization.
- Unicode preservation.
- Successful document and chunk record read-back.
- Equality between in-memory records and records reconstructed after serialization and read-back.
- Pydantic validation after reading.
- Duplicate identity rejection.
- Chunk-to-document ownership consistency.

Actual record counts, file sizes, and corpus-specific results are maintained locally.

## 8. Test Evidence

Automated tests cover:

- Document and chunk identity.
- Metadata schema validation.
- Provenance enrichment.
- JSONL persistence and read-back.
- Unicode round-trips.
- Invalid records and duplicate identities.
- Write-safety behavior.

Test execution results are maintained separately from this public methodology document.

## 9. Known Limitations and Observations

- Unknown licensing information must remain unknown until independently established.
- OCR is outside the scope of this stage.
- Tokenizer offset behavior and source-character preservation depend on the configured tokenizer and its validation.
- Formula-related glyph preservation follows the existing cleaning policy.
- Atomic replacement applies to individual metadata files, not the complete multi-file output.
- Generated metadata remains local unless explicitly reviewed and approved for publication.

## 10. Stage 7 Completion Boundary

Stage 7 implementation is complete.

Completed capabilities:

- Deterministic document identity.
- Deterministic chunk identity.
- Strict metadata schema validation.
- Provenance and configuration enrichment.
- Page diagnostics attached to chunks.
- Document and chunk JSONL persistence.
- Validated metadata read-back.
- Duplicate identity and cross-record consistency checks.

Phase 2, including Stage 8 validation and integration, is complete.
