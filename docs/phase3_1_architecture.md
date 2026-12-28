# Multilingual RAG — Phase 3 Architecture and Implementation Plan

**Project:** Multilingual RAG — One Space, Many Languages\
**Phase:** 3 — Embeddings, Retrieval and Evaluation\
**Stage:** 3.1 — Architecture and Implementation Planning\
**Document version:** 1.5\
**Date:** 4 December 2026
**Status:** APPROVED v1.5 (user approval 4 December 2026)

---

# 1. Purpose and scope

## 1.1 Purpose

Phase 3 implements and evaluates the embedding and retrieval components of the Multilingual RAG project.

The system must support Hindi-language questions against primarily English-language PDF documents.

The intended processing flow is:

1. Load persisted chunks produced by Phase 2.
2. Encode document chunks into multilingual vector embeddings.
3. Encode Hindi and English questions into query embeddings.
4. Retrieve relevant English document chunks.
5. Compare exact NumPy retrieval against FAISS retrieval.
6. Evaluate cross-language retrieval using independently authored evaluation questions and evidence labels.
7. Preserve document, page and chunk provenance throughout the process.

## 1.2 Scope

Phase 3 covers:

- Pinned multilingual E5 model configuration.
- Passage and query embedding.
- Embedding validation and reproducibility.
- NumPy exact cosine-similarity retrieval.
- FAISS indexing, persistence and reload.
- NumPy-versus-FAISS comparison.
- Hindi-to-English semantic retrieval.
- Public and private evaluation datasets.
- Retrieval evaluation metrics.
- Integration and reproducibility checks.

## 1.3 Out of scope

The following are not part of the initial Phase 3 implementation:

- LLM answer generation.
- Prompt engineering.
- RAG answer synthesis.
- Frontend development.
- Flask backend integration.
- Fine-tuning the embedding model.
- OCR.
- Automatic translation of evaluation questions.
- Automatic generation of evaluation questions from retrieved chunks.

These may be considered in later phases or separate experiments.

---

# 2. Existing project baseline

## 2.1 Phase 2 implementation

Phase 2 Stages 1–8 have been implemented.

Latest integration commit:

`2c6af4a — feat: complete stage 8 ingestion integration`

Existing ingestion pipeline responsibilities include:

- PDF extraction.
- Page diagnostics.
- Reading-order handling.
- Text cleaning.
- Page structure extraction.
- Chunking.
- Metadata generation.
- Persisted ingestion outputs.

The persisted chunk metadata contains 75 chunks.

The exact document count must be read from `documents.jsonl` rather than assumed.

## 2.2 Existing metadata and chunk format

Persisted chunk metadata includes:

- `metadata_schema_version`
- `chunk_id`
- `document_id`
- `source`
- `page_number`
- `chunk_index`
- `start_char`
- `end_char`
- `text`
- `token_count`
- `page_diagnostics`

Chunk metadata is stored in:

`datasets/processed/metadata/chunks.jsonl`

Document metadata is stored in:

`datasets/processed/metadata/documents.jsonl`

The Phase 2 chunking source is `page["cleaned_text"]`.

Per Phase 2 design, chunk offsets refer to cleaned page text, to be verified in Stage 3.2. Cross-page chunking is not performed.


### Page text and chunk source-of-truth

The extracted page representation preserves three distinct text-related fields:

- `text`: original extracted page text, retained as extraction evidence.
- `cleaned_text`: authoritative page text for chunking and character offsets.
- `structure`: supplementary PDF layout information, retained for structural analysis.

Chunk text must be produced by slicing `cleaned_text` using the recorded
`start_char` and `end_char` offsets.

The `structure` field must not be used to reconstruct or replace authoritative
chunk text. The original `text` field must not be used as the offset coordinate
system for persisted chunks.

`page_number` preserves the original one-based page attribution. Chunks do not
cross page boundaries.

The persisted chunk `text` must equal the exact cleaned-page slice:

`chunk.text == cleaned_text[chunk.start_char:chunk.end_char]`

This contract preserves the distinction between extraction evidence,
authoritative chunk content, and supplementary layout information.


Chunk token counts include the E5 passage prefix and special tokens.

The existing chunk metadata does not store the complete cleaned page text. Evidence validation must therefore obtain cleaned page text through the established ingestion outputs or a deterministic local reconstruction process. It must not assume the complete page text is available inside `documents.jsonl`.

## 2.3 Git and artifact policy

Generated and private data must not accidentally enter Git.

The following paths must be root-anchored in `.gitignore`:

- `/models/`
- `/vector_store/`
- `/artifacts/`

The following patterns must also be ignored:

- `*.faiss`
- `*.index`
- `datasets/evaluation/private/`
- `experiments/results/private/`

The old unanchored directory rules such as `embeddings/`, `models/` and `vector_store/` must not unintentionally ignore source packages.

**Ignore-rule verification**

Verified 4 December 2026: root-anchored `/models/`, `/vector_store/` and `/artifacts/` present; `src/multilingual_rag/embeddings/` is not ignored; private evaluation and result paths are ignored.

Generated models, vector indexes and derived artifacts remain local and must not be committed.

Run manifests remain local by default.

**Public-manifest exception:** Public-scope manifests containing no private document IDs or other private information may be copied to `experiments/results/public/` and distributed with corresponding public results. Full-corpus and private-scope manifests must remain local.

The `.gitignore` change and this architecture document must be separate commits. Neither should be committed without explicit user approval.

---

# 3. Model and embedding architecture

## 3.1 Selected embedding model

Model:

`intfloat/multilingual-e5-small`

Pinned model revision:

`614241f622f53c4eeff9890bdc4f31cfecc418b3`

Model properties:

| Property | Decision |
|---|---|
| Model | multilingual-e5-small |
| Revision | Pinned commit hash above |
| Embedding dimension | 384 |
| Maximum sequence length | 512 |
| Runtime | CPU |
| Embedding output dtype | float32 |
| Query prefix | `query: ` |
| Passage prefix | `passage: ` |
| Embedding normalization | L2 normalization |

The model revision must not float to the latest repository version.

All production encoding must use the pinned revision.

## 3.2 Query and passage prefixes

E5 requires different prefixes for queries and passages.

Passage input:

`passage: ` + chunk text

Query input:

`query: ` + question text

These prefixes must be applied consistently.

A query must never accidentally be encoded using the passage prefix, and a passage must never be encoded using the query prefix.

Hindi and English queries both use the query prefix.

English document chunks use the passage prefix.

## 3.3 Normalization

The SentenceTransformer model already contains a normalization layer.

The implementation must inspect and verify the model's actual module configuration.

Explicit normalization may be used as an idempotent safety check, but the implementation must avoid introducing inconsistent normalization between query and passage vectors.

Validation must confirm:

- All embedding values are finite.
- Embedding dimension is 384.
- Vector norms are approximately 1.
- No unexpected NaN or infinite values exist.
- Query and passage vectors use compatible representations.

## 3.4 Sequence length and tokenizer

The selected model has a maximum sequence length of 512 tokens.

The Phase 2 chunker uses a maximum of 450 tokens, including the passage prefix and special tokens.

Per Phase 2 chunking policy and earlier inspection; to be re-verified in Stage 3.2, the inspected tokenizer properties were:

- Tokenizer implementation observed: `XLMRobertaTokenizer`.
- Fast-tokenizer support was observed during the earlier inspection; this is not treated as a separate pinned architectural fact.
- Maximum model sequence length: 512.
- Passage prefix plus special-token overhead: 4 tokens.
- Available content budget: 446 tokens.
- Chunk overlap: 50 tokens.

The actual tokenizer must be loaded from the pinned local model snapshot.

The implementation must independently verify all persisted chunk token counts against the exact pinned tokenizer.

No chunk may exceed the model's maximum sequence length.

No silent truncation is permitted.

## 3.5 Offline execution

The implementation must support offline model loading.

Use:

- `local_files_only=True`
- `HF_HUB_OFFLINE=1`

The application must not silently download another revision if the pinned model files are unavailable.

Missing model files must result in a clear failure or an explicit test skip where the test is designed to skip when the local snapshot is absent.

## 3.6 Reproducibility requirements

Record:

- Model identifier.
- Model revision.
- Tokenizer snapshot file hashes.
- Model file hashes.
- Library versions.
- Device.
- Output dtype.
- Normalization configuration.
- Prefix configuration.
- Batch size.
- Chunk manifest hash.
- Encoding configuration.

The SHA256 of `model.safetensors` must be recorded.

Hash all relevant tokenizer snapshot files rather than assuming that the model revision alone proves local file integrity.

---

# 4. Embedding data architecture

## 4.1 Source of truth

The persisted Phase 2 metadata files remain the source of truth.

The canonical chunk sequence is the exact line order in:

`datasets/processed/metadata/chunks.jsonl`

Do not independently reorder chunks before encoding.

Each vector row must correspond to the chunk with the same position in the canonical chunk sequence.

## 4.2 Chunk and vector relationship

Vectors must not duplicate chunk text or provenance.

The vector storage and metadata storage remain separate.

The relationship is:

`vector row position → chunk_id → chunk metadata`

Retrieval results must be joined back to metadata using `chunk_id`.

Never rely on a vector row position as a permanent chunk identifier.

## 4.3 Chunk manifest

Create a deterministic manifest for each corpus scope.

The manifest must record:

- Corpus scope.
- Ordered chunk IDs.
- Chunk count.
- Source chunk metadata hash.
- Model identifier and revision.
- Tokenizer snapshot file hashes.
- Model file hash.
- Encoding configuration.
- Vector artifact hash.

Ordered chunk-ID manifest hashing:

1. Take chunk IDs in canonical order.
2. Join them with LF (`\n`).
3. Encode as UTF-8.
4. Do not add a trailing newline.
5. Compute SHA256.

The raw `chunks.jsonl` file hash must also be recorded.

## 4.4 Corpus scopes

Maintain separate corpus scopes:

**Full/local scope**

Contains all locally available eligible chunks.

**Public scope**

Contains only chunks from explicitly allowlisted public documents.

Each scope must have its own:

- Chunk sequence.
- Vector matrix.
- Manifest.
- Retrieval index.
- Evaluation results.

A public result must never be generated by searching the full/private index.

---

# 5. Retrieval architecture

## 5.1 Shared ranking result format

Create a shared retrieval result representation in:

`src/multilingual_rag/retrieval/ranking.py`

Each result must include:

- `chunk_id`
- `document_id`
- `page_number`
- `text`
- `score`
- `rank`

The shared result format must not depend on FAISS.

This allows NumPy and FAISS retrieval to produce comparable outputs.

## 5.2 NumPy exact retrieval baseline

Implement the independent exact retrieval baseline in:

`src/multilingual_rag/retrieval/numpy_search.py`

The baseline must:

1. Load stored passage embeddings.
2. Accept a query embedding.
3. Compute similarity against all passage vectors.
4. Return a deterministic ranking.
5. Join results to chunk metadata using `chunk_id`.

Use float32 stored embeddings but convert vectors to float64 for score computation.

Compute dot-product similarity between normalized query and passage embeddings.

For exact score ties, sort by `chunk_id` deterministically.

Tests must cover:

- Correct ranking.
- Correct result metadata.
- Empty corpus.
- Invalid dimensions.
- Non-finite values.
- Exact ties.
- Full ranking when `k = ntotal`.

Near-tie behavior must be investigated separately during Stage 3.7.

**Implementation alignment note (28 December 2026):** The NumPy exact-retrieval module is `retrieval/search.py`, not `retrieval/numpy_search.py`; the existing filename is retained. The shared `SearchResult` also includes `metadata` as an additional field alongside the six fields specified in Section 5.1.

## 5.3 FAISS retrieval

Implement FAISS using:

`IndexFlatIP`

The index must use normalized embeddings so inner product corresponds to cosine similarity.

Create the FAISS index in:

`src/multilingual_rag/retrieval/faiss_index.py`

Maintain a positional mapping sidecar connecting FAISS row positions to canonical chunk IDs.

Do not rely on FAISS internal positions as permanent identifiers.

Do not use `IndexIDMap` in the initial implementation.

The FAISS implementation must support:

- Index construction.
- Index persistence.
- Index reload.
- Dimension validation.
- Vector-count validation.
- Mapping integrity.
- Full ranking when `k = ntotal`.

## 5.4 FAISS persistence and integrity

Persist FAISS index files under ignored generated-artifact locations.

On reload, verify:

- Index dimension.
- Number of indexed vectors.
- Mapping length.
- Ordered chunk manifest hash.
- Source chunk metadata hash.
- Vector artifact hash.

A mismatch must produce a clear integrity failure.

Do not silently rebuild or overwrite an existing index when integrity checks fail.

## 5.5 NumPy versus FAISS comparison

Stage 3.7 must compare NumPy and FAISS using the same:

- Query embeddings.
- Passage vectors.
- Chunk order.
- Corpus scope.
- Metadata mapping.

Compare:

- Scores.
- Ranking order.
- Top-K agreement.
- Full ranking agreement.
- Exact ties.
- Near ties.

Define acceptable floating-point tolerances based on measured results.

Do not assume identical floating-point scores across implementations.

Investigate ranking differences caused by numerical precision separately from genuine retrieval differences.

## 5.6 Optional BM25 baseline

A lexical BM25 baseline may be added after Stage 3.7.

Implementation location:

`src/multilingual_rag/retrieval/bm25_search.py`

Requirements:

- Implement with NumPy.
- Do not add a new dependency.
- Preserve the shared ranking result format.
- Support full ranking.
- BM25 is for English queries only.
- Keep BM25 independent from FAISS.

BM25 is a non-blocking optional experiment. It must not delay the core embedding and FAISS implementation.

---

# 6. Evidence and evaluation data architecture

## 6.1 Independently authored questions

Evaluation questions must be independently authored.

The assistant must not generate evaluation questions by simply rewriting retrieved chunks.

The user authors Hindi questions and their corresponding English equivalents.

The dataset must measure whether the system retrieves evidence for the intended information need, not whether it can match wording copied from a chunk.

## 6.2 Evaluation dataset schema

Each question record must contain:

- `question_id`
- Hindi question.
- English equivalent.
- Evidence list.

The initial dataset must contain exactly one evidence entry per question.

The schema may support multiple evidence entries in a future version, but the initial evaluation dataset must use exactly one.

Each evidence entry contains:

- `document_id`
- `page_number`
- `quote`

Do not store chunk IDs as the primary evidence labels.

Chunk IDs can change when chunking configuration changes.

## 6.3 Dataset header

Each evaluation dataset must have a dataset-level header containing:

- `schema_version`
- `dataset_id`
- `source`
- `licence`
- `extraction_config`
- `cleaning_pipeline_version`
- `cleaning_policy_version`
- `documents`

Each document record must contain:

- `document_id`
- `sha256`
- `source`
- `licence`

The header identifies the dataset and its document provenance. Question records follow the header.

The dataset validator must check the header and document records against the relevant source and document metadata.

## 6.4 Authoring helpers

Provide two authoring helpers to make evidence creation reproducible.

**PDF SHA-256 helper**

A helper must calculate and display the SHA256 hash of a source PDF. Authors use it to confirm the identity of the document before creating evidence labels.

The helper must not modify the PDF.

**Cleaned-page display helper**

A helper must display the cleaned text of a selected document page so the author can identify and copy an evidence quote.

The helper must identify the document and page number being displayed.

It must display the actual cleaned page text, not a separately normalized or rewritten version.

These helpers support authoring only. They must not automatically generate questions or evidence labels.

## 6.5 Evidence quote matching

Evidence quotes must be matched against cleaned page text.

Matching policy:

- Use Python `str.isspace()` semantics.
- Collapse consecutive whitespace runs to one space.
- Trim leading and trailing whitespace.
- Keep matching case-sensitive.
- Do not use case folding.
- Do not introduce Unicode normalization beyond the existing cleaning policy.
- Do not automatically join hyphenated words.
- Do not automatically substitute ligatures.
- Minimum quote length: 20 Unicode codepoints.
- Maximum quote length: 300 Unicode codepoints.

The validator must maintain an offset map between normalized matching text and original cleaned page text.

The resulting `start_char` and `end_char` offsets must refer to the original cleaned page text.

`end_char` is exclusive and must point immediately after the final matched character, without including trailing whitespace.

Multiple matches must be treated as ambiguous and must fail validation.

## 6.6 Evidence authoring and validator-derived fields

Authors supply only:

- `document_id`
- `page_number`
- `quote`

The validator derives:

- `start_char`
- `end_char`
- `match_status`
- `validation_warnings`

Authors must not manually supply or edit the derived fields.

The validator is responsible for matching the quote against cleaned page text, mapping offsets, identifying ambiguous or missing matches and recording validation results.

## 6.7 Evidence coverage

Evidence coverage must be checked using document ID and page number.

A chunk covers evidence only when:

- It belongs to the same document.
- It belongs to the same page.
- Its character offsets fully contain the evidence offsets.

The relationship is:

`chunk.start_char <= evidence.start_char`

and

`chunk.end_char >= evidence.end_char`

The validator must not treat a chunk on another page as covering the evidence.

The assumption that:

`chunk.text == page_text[start_char:end_char]`

must be verified against the actual local corpus before evidence labels are authored.

A mismatch must trigger investigation rather than being silently accepted.

## 6.8 Evidence-validator tests

These tests belong to Stage 3.9 preparation.

Use synthetic fixtures and the committed CC BY corpus only. Do not include private evaluation questions, private evidence labels or private documents in committed tests.

Required independent tests:

1. **PDF identity:** a PDF SHA256 mismatch is a hard failure.
2. **Version changes:** extraction or cleaning version mismatches produce warnings and require quote re-matching; they are not automatic failures when evidence can be matched unambiguously.
3. **Missing evidence:** a quote that cannot be found must fail validation.
4. **Ambiguous evidence:** a quote matching multiple locations must fail rather than selecting one arbitrarily.
5. **Case sensitivity:** case-folded matches must not be accepted.
6. **Whitespace handling:** consecutive whitespace is collapsed using Python `str.isspace()` semantics, with leading and trailing whitespace trimmed.
7. **Offset mapping:** normalized quote positions must map correctly to original cleaned page text.
8. **Exclusive end offsets:** `end_char` points immediately after the final matched character and excludes trailing whitespace.
9. **Quote length:** quotes shorter than 20 or longer than 300 Unicode codepoints must be rejected.
10. **Same-page coverage:** evidence coverage must be checked against chunks from the same document and page.
11. **Multiple covering chunks:** when more than one chunk fully covers an evidence span, the validator must handle and report the result deterministically.
12. **Uncovered evidence:** evidence not fully covered by any chunk must be reported separately and must not silently enter retrieval metrics.

The real-corpus chunk-offset integrity test is separate and belongs to Stage 3.2. It must pass before any evidence labels are authored.

## 6.9 PDF identity and version information

The evaluation dataset must identify its source documents.

Record:

- Document ID.
- PDF SHA256.
- Source.
- Licence.
- Extraction version.
- Cleaning version.

PDF hash mismatches must fail validation.

Extraction or cleaning version changes must trigger warnings and quote re-matching.

If a quote cannot be matched uniquely after re-matching, validation must fail.

## 6.10 Public document allowlist

Create:

`datasets/evaluation/public_document_allowlist.json`

All documents are private by default.

A document can be included in public evaluation only when explicitly listed in the allowlist.

The allowlist must contain the document identity and source/licence information needed to verify public eligibility.

The public dataset validator must reject any document ID not present in the allowlist.

It must also verify the relevant source and licence information.

A document must never become public merely because it exists in the local corpus.

## 6.11 Dataset and result separation

Use separate directories:

Public evaluation data:

`datasets/evaluation/public/`

Private evaluation data:

`datasets/evaluation/private/`

Public results:

`experiments/results/public/`

Private results:

`experiments/results/private/`

Private datasets and results must remain local and ignored by Git.

Public datasets must contain only allowlisted documents and appropriately licensed content.

---

# 7. Public and full-corpus embedding separation

## 7.1 Independent public encoding

Public vectors must be freshly encoded from the public-only chunk sequence.

Do not create the published public vector matrix by selecting rows from the full-corpus vector matrix.

The public scope must have its own:

- Chunk sequence.
- Vector matrix.
- Manifest.
- Vector hash.
- Index.
- Results.

## 7.2 Local diagnostic comparison

A local-only diagnostic may compare:

1. Public vectors freshly encoded from public-only chunks.
2. The corresponding row-selected vectors from the full-corpus matrix.

Compare vector values using a tolerance established empirically during Stage 3.4.

Also compare resulting rankings.

The diagnostic is for reproducibility investigation only.

Row-selected vectors from the full-corpus matrix must not be used as the published public embedding artifact or public retrieval result source.

## 7.3 Public result reproducibility

Public results must be reproducible using only:

- Public documents.
- Public chunks.
- Public vectors.
- Public manifest.
- Public index.
- Public evaluation dataset.

No private document IDs, private evidence labels or private corpus information may leak into public artifacts.

Public-scope manifests without private information may be distributed with public results under `experiments/results/public/`.

---

# 8. Evaluation architecture

## 8.1 Evaluation principles

Evaluation must be based on independently authored evidence labels.

The evaluation harness must distinguish:

- Evidence-level retrieval.
- Chunk-level retrieval.
- Ranking quality.
- Corpus coverage.

The system must support both public and full local evaluation.

## 8.2 Metrics and relevance definition

A chunk is relevant if and only if it fully covers the validated evidence span.

A chunk is considered covering evidence only when it belongs to the same document and page and its character offsets fully contain the validated evidence offsets.

Overlapping chunks that each fully cover the evidence span are all relevant.

Evidence is counted as retrieved at K if at least one covering chunk appears in the top K results.

The evaluation must use the following K values:

- K = 1
- K = 3
- K = 5
- K = 10

For full ranking, use `k = ntotal`.

**Evidence-level Recall@K**

Measures whether the validated evidence is retrieved within the top K.

Because the initial dataset has exactly one evidence entry per question, evidence-level Recall@K is identical to Hit@K. Report it once, not as two separate metrics.

**Chunk-level Precision@K**

Measures the fraction of the top K retrieved chunks that are relevant under the evidence-coverage definition above.

**Mean Reciprocal Rank (MRR)**

For each question, use the rank of the first covering chunk in the full ranking. If no covering chunk exists in the full ranking, its reciprocal rank is zero.

Use the full ranking for MRR, not only the top K results.

All retrieval backends must support full ranking when `k = ntotal`.

## 8.3 Uncovered evidence

Evidence not covered by any chunk must be reported separately.

Do not silently count uncovered evidence as a retrieval failure.

Report:

- Total questions.
- Questions with valid evidence.
- Questions with uncovered evidence.
- Questions excluded from retrieval metrics.
- Reasons for exclusion.

Coverage must be established before retrieval evaluation.

## 8.4 Aggregate reporting

Report:

- Per-query metrics.
- Aggregate metrics.
- Public-scope metrics.
- Full local-scope metrics.
- Hindi query performance.
- English equivalent performance.
- Paired Hindi-English comparison.

Distinguish micro and macro aggregation.

## 8.5 Statistical uncertainty

For binomial proportions, report Wilson confidence intervals where appropriate.

For MRR, use bootstrap confidence intervals.

Use paired comparisons for Hindi and English versions of the same questions.

An exact McNemar test may be used for paired binary success outcomes.

Because multiple questions may refer to the same document, ordinary Wilson intervals can be optimistic when observations are correlated by document.

This limitation must be stated in evaluation reports.

## 8.6 Evaluation dataset size

The initial target is at least 30 independently authored Hindi questions with English equivalents.

This dataset is useful for initial system comparison but has limited statistical power.

Do not present results from 30 questions as conclusive evidence of general multilingual retrieval quality.

Report uncertainty and limitations.

---

# 9. Reproducibility and validation

## 9.1 Embedding reproducibility

Record and validate:

- Model revision.
- Tokenizer snapshot file hashes.
- Model and tokenizer file hashes.
- Python version.
- Library versions.
- Device.
- Data type.
- Prefixes.
- Normalization.
- Batch size.
- Input chunk manifest.
- Output vector hash.

## 9.2 Numerical validation

Check:

- Vector shape.
- Vector dtype.
- Finite values.
- Norms.
- Similarity ranges.
- Batch consistency.
- Repeat-encoding consistency.

Establish tolerances empirically rather than assuming bit-for-bit reproducibility across different hardware or library implementations.

The initial implementation target is CPU execution.

## 9.3 Test-data policy

Committed tests must use:

- Synthetic fixtures.
- Committed CC BY documents and derived permitted test fixtures.

Private evaluation data must not be committed.

Local corpus checks must be local-only and must not download documents or model files.

Tests that require the local corpus must skip clearly when it is absent.

## 9.4 Model smoke test

The existing E5 smoke test must be corrected during Stage 3.2.

Required corrections:

- Pin the exact model revision.
- Load with `local_files_only=True`.
- Skip cleanly when the pinned snapshot is absent.
- Validate Hindi query and English passage encoding.
- Validate 384-dimensional output.
- Validate finite values.
- Validate cosine similarity range.

Do not silently download the model during automated tests.

---

# 10. Implementation module layout

Planned package structure:

```text
src/
└── multilingual_rag/
    ├── ingestion/
    │   └── (existing Phase 2 implementation)
    │
    ├── embeddings/
    │   ├── __init__.py
    │   ├── config.py
    │   ├── model.py
    │   ├── encoder.py
    │   └── validation.py
    │
    ├── retrieval/
    │   ├── __init__.py
    │   ├── ranking.py
    │   ├── numpy_search.py
    │   ├── faiss_index.py
    │   └── bm25_search.py
    │
    └── evaluation/
        ├── __init__.py
        ├── dataset.py
        ├── metrics.py
        └── evaluator.py
```

The optional `bm25_search.py` is implemented only after Stage 3.7 and is non-blocking.

The architecture must preserve separation between embedding, retrieval and evaluation responsibilities.

---

# 11. Phase 3 implementation roadmap

## Stage 3.1 — Architecture and implementation planning

**Status:** APPROVED v1.5 (user approval 4 December 2026).

Deliverables:

- Final architecture document.
- Model and retrieval decisions.
- Evaluation and evidence policy.
- Public/private data policy.
- Stage-by-stage implementation plan.
- Verified Git ignore rules.

Exit conditions:

- All architecture decisions documented.
- Reviewer amendments incorporated.
- User explicitly approves the architecture.

## Stage 3.2 — Pinned E5 configuration and tests

Implement the pinned model configuration and its tests.

Five exit items:

1. Configuration module and tests for model identifier, pinned revision, prefixes, normalization, dtype, device and batch configuration.
2. Corrected offline model smoke test.
3. Local-only tokenizer gate that independently checks all persisted chunks and verifies stored token counts.
4. Model and tokenizer snapshot file hashes.
5. Real-corpus chunk-offset integrity test.

Tokenizer gate requirements:

- Use the exact pinned tokenizer.
- Use the existing `TokenizerAdapter` where applicable.
- Re-tokenize every persisted chunk.
- Verify exact equality with stored `token_count`.
- Verify no chunk exceeds the permitted model sequence length.
- Record tokenizer snapshot file hashes.
- Provide a local-only command.
- Skip clearly when the local corpus or pinned snapshot is absent.
- Run before Stage 3.3.
- The local-only tokenizer gate and the real-corpus offset test must not print private chunk text.

The real-corpus offset test must verify that chunk text and offsets correspond to cleaned page text.

It must pass before any evidence labels are authored.

Complete each exit item independently and verify it before proceeding.

## Stage 3.3 — Passage and query encoders

Implement:

- Passage encoder.
- Query encoder.
- Batch encoding.
- Hindi and English query encoding.
- Persisted chunk encoding.
- Chunk ID and provenance preservation.
- Vector output validation.

No chunk metadata or IDs may be regenerated unnecessarily.

## Stage 3.4 — Embedding validation and reproducibility

Validate:

- Vector dimensions.
- Dtype.
- Finite values.
- Normalization.
- Batch consistency.
- Repeat-encoding consistency.
- Vector persistence.
- Manifest integrity.
- Public fresh-encoding versus full-row-selected diagnostic.

Establish empirical numerical tolerances.

## Stage 3.5 — NumPy exact retrieval baseline

Implement independent exact cosine-similarity retrieval.

Validate deterministic tie handling, ranking output and metadata joins.

## Stage 3.6 — FAISS indexing and persistence

Implement:

- `IndexFlatIP`.
- Index construction.
- Positional mapping sidecar.
- Index persistence.
- Index reload.
- Integrity checks.
- Full ranking.

## Stage 3.7 — NumPy and FAISS comparison

Compare both implementations using identical query vectors, passage vectors and corpus scopes.

Investigate numerical differences, exact ties and near ties.

After this stage, the optional BM25 baseline may be implemented without blocking subsequent work.

## Stage 3.8 — Hindi-to-English semantic retrieval

Test whether Hindi questions retrieve relevant English passages.

Use controlled, independently authored examples.

Inspect retrieval results and failure cases.

Do not use answer generation as a substitute for retrieval evaluation.

## Stage 3.9 — Evaluation dataset and evidence validation

Prepare:

- Public document allowlist.
- Public evaluation dataset.
- Private local evaluation dataset.
- Independently authored Hindi questions.
- English equivalents.
- Evidence labels.
- Evidence-validator tests.

Initial target: at least 30 Hindi questions with English equivalents.

Each initial question must have exactly one evidence entry.

Run the validator before retrieval metrics.

## Stage 3.10 — Evaluation harness

Implement:

- Evidence-level Recall@K.
- Chunk-level Precision@K.
- MRR.
- Per-query results.
- Aggregate results.
- Public and full local results.
- Hindi-English paired comparison.
- Uncertainty reporting.
- Coverage and exclusion reporting.

## Stage 3.11 — Integration review and closeout

Verify:

- Complete embedding pipeline.
- NumPy retrieval.
- FAISS retrieval.
- Index persistence and reload.
- Public/private separation.
- Evaluation correctness.
- Reproducibility manifests.
- Tests.
- Documentation.
- Git status and artifact policy.

Prepare a Phase 3 completion report.

---

# 12. Parked experiments

The following experiments are intentionally deferred and must not interrupt the core implementation:

1. PDF reading-order sorting differences.
2. Alternative chunk sizes.
3. Alternative chunk overlap.
4. Header and footer removal.
5. Hyphen joining.
6. Ligature and bullet normalization.
7. Tokenizer behavior on unusual Unicode characters.
8. Other embedding models.
9. BM25 lexical retrieval.
10. Alternative FAISS index types.

Experiments must be independently documented and must not silently change the baseline configuration.

---

# 13. Known limitations and risks

1. The current corpus contains 75 persisted chunks.
2. The exact document count must be confirmed from `documents.jsonl`.
3. The selected embedding model has a 512-token maximum sequence length.
4. The initial evaluation target of 30 questions provides limited statistical power.
5. Cross-language retrieval performance must be established experimentally, not assumed.
6. Numerical results can vary with hardware and library implementation.
7. Public/private separation depends on strict document allowlisting and artifact handling.
8. Evidence labels depend on stable document hashes, cleaning versions and accurate character offsets.
9. Retrieval quality does not establish answer-generation quality.
10. A successful smoke test does not prove retrieval effectiveness.

---

# 14. Completion criteria

Phase 3 is complete only when:

- Pinned E5 configuration is implemented and validated.
- All persisted chunks pass the tokenizer gate.
- Real-corpus chunk offsets pass validation.
- Passage and query encoders work correctly.
- Embedding artifacts and manifests are reproducible.
- NumPy exact retrieval works.
- FAISS retrieval and persistence work.
- NumPy and FAISS comparison is documented.
- Hindi-to-English retrieval is evaluated.
- Public and private evaluation datasets are separated.
- Evidence validation is reliable.
- Evaluation metrics are independently tested.
- Public results can be reproduced from public-only artifacts.
- Tests and integration checks pass.
- Documentation is updated.

---

# 15. Approval and change control

This document defines the planned architecture and implementation boundaries.

Stage 3.1 is approved as v1.5 on 4 December 2026.

No implementation may skip the approved stage order unless a documented dependency requires a change.

Each stage must be completed and verified before proceeding to the next stage.

Do not:

- Commit without explicit user approval.
- Push without explicit user approval.
- Regenerate Phase 2 ingestion artifacts unnecessarily.
- Modify existing passing code without a reason.
- Introduce new dependencies without documenting and approving the need.
- Mix private evaluation data into public artifacts.
- Change the pinned model revision silently.

**Git commit separation:**

1. `.gitignore` fix — separate commit.
2. Phase 3 Stage 3.1 architecture document — separate commit.

Both commits require explicit user authorization.

---

# 16. Stage 3.1 approval checklist

- [x] Model and revision decision accepted.
- [x] Query and passage encoding policy accepted.
- [x] Tokenizer and sequence-length gates accepted.
- [x] Embedding storage and manifest policy accepted.
- [x] NumPy retrieval design accepted.
- [x] FAISS design accepted.
- [x] Public/private corpus separation accepted.
- [x] Evidence validation policy accepted.
- [x] Evidence relevance and coverage definition accepted.
- [x] Evaluation metrics and K values accepted.
- [x] Stage-by-stage implementation roadmap accepted.
- [x] `.gitignore` verification recorded.
- [x] Public manifest clarification recorded.
- [x] Evidence-validator tests included.
- [x] Authoring helpers and dataset header specified.
- [x] User approved Stage 3.1 on 4 December 2026.

**Status: APPROVED v1.5 (user approval 4 December 2026).**
