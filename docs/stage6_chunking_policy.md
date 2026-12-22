# Stage 6: Page-Level Token Chunking Policy

**Status:** Implementation verification complete
**Pipeline area:** PDF ingestion and page-level chunking
**Chunker version:** 0.1

## 1. Purpose and Scope

Stage 6 converts extracted PDF pages into bounded text chunks suitable for
multilingual embedding and later retrieval.

Its objectives are to:

- Use the Stage 4 `cleaned_text` representation as the authoritative source.
- Preserve page boundaries and one-based page numbers.
- Produce deterministic token-offset-based chunks.
- Respect the configured multilingual E5 model-input token limit.
- Preserve source-character offsets and exact source slices.
- Retain meaningful overlap between adjacent chunks.
- Preserve Unicode and characters not represented by tokenizer offsets.
- Provide reproducible chunking configuration and output records.

Stage 6 implements page-level token chunking. It does not implement semantic
paragraph reconstruction, heading detection, table reconstruction, or
cross-page joining.

## 2. Input Source and Page-Boundary Policy

The authoritative input for chunking is each extracted page's `cleaned_text`.

The extraction pipeline retains separate representations:

| Field | Role in Stage 6 |
|---|---|
| `text` | Original extracted page text; retained as source evidence |
| `cleaned_text` | Authoritative input to the chunker |
| `cleaning` | Audit information from Stage 4 |
| `structure` | Supplementary structural information; not used to rebuild chunk text |
| `page_number` | Original one-based page number |

The chunker does not reconstruct page text from structural spans.

Each page is processed independently:

- Chunks never join text from separate pages.
- Chunk character offsets refer to the page's `cleaned_text`.
- Page numbers remain one-based.
- Chunk indices start at zero independently on each page.
- Empty or whitespace-only pages produce no chunks.

This preserves the Stage 5 page-boundary and provenance policy.

## 3. Tokenizer and Model-Input Constraints

The configured tokenizer is:

`intfloat/multilingual-e5-small`

The inspected model and tokenizer have a maximum sequence length of 512 tokens.

The initial chunking configuration is:

| Setting | Value |
|---|---:|
| Model maximum sequence length | 512 |
| Configured maximum total input | 450 |
| Passage prefix | `passage: ` |
| Prefix and special-token overhead | 4 tokens in the inspected tokenizer |
| Derived text-token budget | 446 tokens |
| Overlap | 50 tokens |
| Whitespace snapping | Enabled |
| Chunker version | `0.1` |

The 450-token configured limit leaves a margin below the model's 512-token
maximum.

The effective text-token budget is derived from the actual tokenizer by
encoding the configured prefix with special tokens. It is not hardcoded.

The measured prefix overhead is four tokens for the inspected E5 tokenizer.
The adapter calculates this value at initialization.

### 3.1 Exact final token validation

Prefix and page text may tokenize non-additively when concatenated.

Therefore, the derived text-token budget is an initial conservative estimate,
not the final safety check.

Every final chunk is re-tokenized with:

- The configured passage prefix.
- Special tokens enabled.
- Truncation disabled.

A chunk is accepted only when its complete model input is at or below
`max_tokens`.

If a candidate exceeds the configured limit, the window budget is reduced
and the chunks are generated again. The implementation does not rely on
silent tokenizer truncation.

## 4. Windowing and Overlap Policy

Chunk windows are generated from tokenizer character offsets.

Token and character ranges use zero-based, end-exclusive indexing.

The windowing algorithm:

1. Starts from the first source token.
2. Creates a window up to the configured text-token budget.
3. Prefers whitespace-delimited word boundaries when possible.
4. Uses a hard token boundary when no suitable word boundary exists.
5. Moves the next window start to retain the configured overlap where possible.
6. Preserves token and character coverage.
7. Bridges source-character gaps between adjacent windows when the tokenizer
   does not assign offsets to some source characters.

Whitespace snapping is a boundary preference, not permission to discard text.

The configured overlap is 50 tokens. Actual overlap can vary when word-boundary
snapping is applied.

Long words and text without whitespace can use hard token boundaries.

The windowing implementation accepts monotonic overlapping or duplicate
token offsets because tokenizers can legitimately produce such mappings.
Reversed or out-of-range offsets are rejected.

## 5. Source-Character Preservation

Chunk text is always obtained by slicing the original page's `cleaned_text`
using the recorded character offsets.

For each chunk:

`chunk_text == cleaned_text[start_char:end_char]`

The implementation does not independently normalize, rewrite, or reconstruct
chunk text.

Every non-whitespace source character must be covered by at least one chunk
span. Adjacent windows may overlap.

Characters that the tokenizer does not assign offsets to must not silently
disappear from chunk text. The windowing logic bridges gaps between adjacent
windows so that ignored source characters remain represented in the source
slices.

Stage 6 does not introduce additional Unicode normalization or cleaning.
Stage 4 cleaning rules remain authoritative.

## 6. Chunk Record Contract

Each page-level chunk is represented by a dictionary with the following
fields:

| Field | Type | Meaning |
|---|---|---|
| `source` | string | Source PDF filename |
| `page_number` | integer | One-based source page number |
| `chunk_index` | integer | Zero-based index within the page |
| `start_char` | integer | Inclusive start offset in `cleaned_text` |
| `end_char` | integer | Exclusive end offset in `cleaned_text` |
| `text` | string | Exact source slice for this chunk |
| `token_count` | integer | Total tokens including passage prefix and special tokens |

Chunk indices restart on each page.

Stable document-level and chunk-level identifiers are not assigned here.
Those belong to Stage 7, together with the document-to-chunk metadata linkage.

## 7. PDF Integration Output

The document-level `chunk_pdf` function:

- Calls the existing PDF extractor.
- Passes each extracted page independently to `chunk_page`.
- Aggregates page-level chunk records.
- Retains source, file path, PDF metadata, extraction configuration, and page count.
- Records the chunker version and relevant chunking configuration.
- Reports total chunk count, pages with chunks, and empty pages.

The returned document-level result includes:

- `source`
- `file_path`
- `page_count`
- `metadata`
- `extraction_config`
- `chunking_config`
- `chunks`
- `chunk_count`
- `pages_with_chunks`
- `empty_pages`

## 8. Implementation Modules

| Module | Responsibility |
|---|---|
| `chunk_config.py` | Immutable configuration and validation |
| `chunk_windows.py` | Pure token-offset window generation |
| `chunk_tokenizer.py` | Fast tokenizer adapter, offsets, and exact token counts |
| `chunk_page.py` | Page-level chunk creation and final token-limit guard |
| `chunk_pdf.py` | PDF extraction and document-level chunk integration |

The windowing core is independent of model loading. Unit tests can exercise
its behavior using handmade offsets.

The tokenizer adapter requires a fast tokenizer with offset mapping support.

## 9. Corpus Verification

The implementation supports reproducible validation using configurable document inputs and the real tokenizer.

### 9.1 Chunking Results

Chunking results depend on the input documents, extracted text, tokenizer and configured chunking parameters.

For reproducibility, record the following measurements when running a corpus audit:

- Number of input documents and extracted pages.
- Number of generated chunks.
- Number of pages that produced chunks.
- Number of pages that produced no chunks.
- Maximum token count observed per chunk.

Document-level measurements and corpus-specific statistics are retained in local experiment records rather than this public methodology document.

### 9.2 Coverage Audit

A real-tokenizer coverage audit should verify:

- Every non-whitespace source character is covered by at least one chunk.
- Each chunk's text matches its recorded source slice.
- No chunk exceeds the configured model-input token limit.
- Page boundaries and source offsets remain valid.

Audit measurements and corpus-specific results are retained in local experiment records.

### 9.3 Automated Tests

Automated tests cover configuration validation, token-window behavior, tokenizer adapter behavior, page chunking, PDF integration, and regression behavior from earlier ingestion stages.

Test execution results are maintained separately from this public methodology document.

## 10. Limitations and Deferred Work

The following remain outside Stage 6:

- Semantic paragraph reconstruction.
- Heading and section detection.
- Automatic repeated-header and footer removal.
- Page-number removal.
- Automatic hyphen joining.
- Bullet and list reconstruction.
- Table reconstruction.
- Cross-block and cross-page joining.
- Layout-aware or semantic chunking.
- Stable chunk identifiers and document-to-chunk metadata linkage.
- Retrieval-based comparison of different chunk sizes and overlap settings.

The initial 450-token maximum and 50-token overlap are implementation
configuration choices, not empirically established retrieval optima.

Future retrieval experiments should compare chunk sizes and overlap settings
using a documented evaluation set. The current implementation does not claim
that this configuration is optimal for retrieval quality.

Stage 7 owns stable identifiers and chunk metadata linkage. Later retrieval
experiments should evaluate chunk-size and overlap alternatives without
changing the source-preservation contract.

## 11. Stage 6 Completion Criteria

Stage 6 is considered implemented and verified when:

- [x] Chunk configuration is immutable and validated.
- [x] Tokenizer offsets are obtained without truncation.
- [x] Prefix and special-token overhead are accounted for.
- [x] Final chunks are checked against the configured total-token limit.
- [x] Page-level chunks retain source offsets and page numbers.
- [x] Empty pages produce no chunks.
- [x] Source text and non-whitespace character coverage are preserved.
- [x] Pages are chunked independently.
- [x] PDF integration returns aggregate chunking information.
- [x] PDF integration and document-level chunk aggregation validated.
- [x] Token and source-character coverage validation implemented.
- [x] Automated tests cover chunking configuration, token limits, source preservation, and PDF integration.

---

**Stage 6 policy principle:** Create bounded, reproducible chunks from
authoritative cleaned page text. Preserve source slices, token limits, and
page-level provenance; do not infer semantic structure or join pages without
separate evidence and policy.
