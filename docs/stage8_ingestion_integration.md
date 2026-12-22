# Stage 8 - Ingestion Integration and Reliability

## Objective

Integrate the document ingestion stages into a reproducible pipeline and verify stable document identity, metadata consistency, tokenizer limits, and output persistence.

## Stage 8.1 - Stable Document Identity

- Document IDs use the format `doc_<sha256>`.
- The SHA256 hash is calculated from the actual PDF file contents.
- Renaming a PDF does not change its document ID.
- PDFs with identical content are rejected as duplicates.
- Provenance records are keyed by document ID rather than filename.
- Missing provenance fields default to `unknown`.
- Orphan provenance entries and malformed document IDs are rejected.
- Human-readable filenames remain available in the corpus manifest.

## Stage 8.2 - Cross-File Metadata Validation

The metadata validator checks consistency between the corpus manifest, document records, and chunk records.

Checks include:

- Valid and unique document IDs and manifest hashes.
- Document identity matching the manifest SHA256.
- Matching filenames, page counts, and document hashes.
- Unique chunk IDs and valid parent document references.
- Matching chunk and document source values.
- Valid chunk page numbers and declared chunk counts.
- Consistent pages-with-chunks and empty-page counts.
- Contiguous chunk indices within each document and page.

The validator does not perform file I/O or mutate the supplied records. Empty chunk lists are permitted for corpora containing documents without extractable text.

## Stage 8.3 - Tokenizer Limit Investigation

The configured embedding model is `intfloat/multilingual-e5-small`.

Verified configuration:

- Model sequence limit: 512 tokens.
- Configured maximum chunk length: 450 tokens.
- Passage prefix: `passage: `.
- Fast tokenizer required.
- Token counting includes the passage prefix.

The observed warning came from a diagnostic test that deliberately tokenized text longer than the model limit without truncation. It did not demonstrate that persisted ingestion chunks exceeded the configured limit.

The persisted corpus contained 75 chunks. The maximum prefixed chunk length was 450 tokens, and no chunk exceeded 512 tokens.

No warning suppression or dependency changes were justified by this investigation.

## Stage 8.4 - Reproducible Ingestion Pipeline

The Python API `run_ingestion()` coordinates the following operations:

1. Discovers PDF files in deterministic relative-path order.
2. Builds the corpus manifest and document provenance.
3. Extracts and enriches each document.
4. Creates page-level token-aware chunks.
5. Validates document and chunk metadata against the manifest.
6. Writes document and chunk JSONL files.
7. Writes the corpus manifest.

The pipeline checks output-path collisions, input-file collisions, and existing outputs when `overwrite=False`.

Generated outputs:

- `configs/corpus_manifest.json`
- `datasets/processed/metadata/documents.jsonl`
- `datasets/processed/metadata/chunks.jsonl`

The function returns the output paths and document and chunk counts.

## Persistence and Reliability Notes

- Individual output files use temporary files and atomic replacement during writing.
- The complete set of manifest and metadata files is not committed as one atomic transaction. If metadata persistence succeeds but manifest persistence fails, the metadata files may contain new data while the manifest remains old.
- `read_and_validate_corpus_metadata()` provides a read-back check for cross-file consistency, but does not roll back or repair partially updated outputs.
- The command-line entry point supports help, provenance listing, local-only tokenizer loading, sorting, and explicit overwrite.
- Existing metadata output files are protected by the default `overwrite=False` setting.
- Output paths must remain inside the project directory.

## Verified Corpus and Tests

The current sample corpus contains:

- 5 PDF documents.
- 42 pages.
- 75 persisted chunks.

Verification results:

| Verification | Result |
|---|---|
| Stable document identity tests | Passed |
| Metadata schema and storage tests | Passed |
| Cross-file metadata validation tests | Passed |
| Pipeline-focused tests (earlier run) | 10 passed |
| Full test suite after Stage 8.4 (historical) | 396 passed |
| Final full test suite after Stage 8.5 review | 404 passed in 49.81s |
| Combined metadata storage tests | 19 passed |
| Real scanned-corpus regression test | 1 passed |
| Two-run determinism test | 1 passed |
| CLI tests | 2 passed |
| Persisted cross-file validation | 5 documents, 75 chunks, 5 manifest records |
| Generated manifest comparison | Identical to existing manifest |
| Pipeline output read-back | Verified |
| `git diff --check` | No whitespace errors |

The historical result of 396 passed was recorded after Stage 8.4 implementation. The final full test suite after Stage 8.5 review completed with 404 passed in 49.81 seconds.

## Stage 8 Status

- Stage 8.1 - Stable document identity: Complete.
- Stage 8.2 - Cross-file metadata validation: Complete.
- Stage 8.3 - Tokenizer warning investigation: Complete.
- Stage 8.4 - Reproducible ingestion pipeline: Complete.
- Stage 8.5 - Final integration review and documentation closeout: In progress.

## Scope Boundary

Stage 8 completes the document ingestion and metadata preparation pipeline.

Embedding generation, vector indexing, semantic retrieval, retrieval evaluation, grounded answer generation, and application integration remain future development work.
