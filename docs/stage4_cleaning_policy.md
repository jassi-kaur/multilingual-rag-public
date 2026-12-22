# Stage 4 Ã¢â‚¬â€ Text Cleaning Policy

**Policy version:** 0.9
**Status:** Draft
**Stage:** Phase 2 Ã¢â‚¬â€ Stage 4 (Text Cleaning & Normalization)

## 1. Purpose

Define a controlled, conservative, evidence-driven text-cleaning policy
for extracted PDF text in the Multilingual RAG project.

Cleaning must improve text suitability for retrieval without compromising
meaning, multilingual content, source traceability, page mapping,
reproducibility, or preservation.

## 2. Foundational Preservation Contract

- Raw extracted text is immutable.
- Cleaning produces a separate representation.
- Raw and cleaned text remain available for comparison.
- Cleaning must be reproducible and traceable.
- Page mapping must be maintained.
- Reversibility and comparison must be supported where feasible.
- Uncertain transformations must favour preservation over speculative correction.
- Suspected extraction damage may be flagged instead of corrected or removed.
- Stage 4 must not prematurely define the detailed Stage 7 provenance schema.

## 3. Closed-World Rule

Only transformations explicitly listed in this policy are permitted.

Any unlisted transformation is not permitted until it is formally added
to a policy category through an amendment.

Examples are not blanket permissions for similar or unspecified operations.

## 4. Transformation Categories

### Category A Ã¢â‚¬â€ Permitted Transformations

These transformations are permitted only under their specified conditions
and after the required validation.

| Transformation | Conditions |
|---|---|
| Remove trailing whitespace on lines | Must not remove meaningful content |

| Normalize tabs in text contexts | Must retain at least one separator; must include negative tests for tabular text |
| Normalize line endings | Handle CRLF, lone CR and LF explicitly |
| Map U+2028 LINE SEPARATOR | Map to LF (`\n`) |
| Map U+2029 PARAGRAPH SEPARATOR | Map to two LF characters (`\n\n`) to preserve a paragraph boundary |

Line-ending mappings are character-level transformations, not paragraph
reconstruction.

Category A rules must satisfy their evidence and validation requirements
before implementation and activation.

### Category B Ã¢â‚¬â€ Conditional Transformations

These transformations require explicit rule definitions, evidence,
positive and negative synthetic fixtures, preservation validation,
scope declarations and required real-corpus validation.

| Transformation | Conditions |
|---|---|
| NFC Unicode normalization | Candidate only; inspect Unicode changes, including Devanagari composition exclusions, in Stage 4.4 |
| Ligature expansion | Explicit character mappings, such as `Ã¯Â¬Â` to `fi`; tests and documented behaviour required |
| Soft-hyphen handling | Must distinguish supported cases from meaningful text; preserve uncertain cases |
| Broken-word/hyphen joining | Strong evidence required; positive and negative fixtures; evidence boundary deferred to Stage 4.5 |
| Bullet/symbol repair | Requires encoding or font evidence; preserve uncertain symbols |
| Non-breaking space and other Unicode whitespace normalization | Inspect character and context; must not flatten structural separation |
| Zero-width and control characters | Inspect before removal; preserve or flag uncertain cases |
| Curly quotes and dashes to ASCII | Evidence must evaluate retrieval impact, not character presence alone |
| Removal of suspected PDF artifacts | Requires evidence and an explicit, tested rule |
| Collapse repeated horizontal spaces | Conditional; requires positive and negative synthetic fixtures, preservation tests for prose, tables, lists and alignment, corpus validation, and an explicitly validated scope. Global collapse is not approved by current corpus evidence |

NFKC is not adopted as a global normalization rule.

Rules justified by retrieval benefit, including candidate curly quote/dash
normalization or NFC normalization where applicable, must reach L3
retrieval validation before activation. Otherwise, they remain disabled.

### Category C Ã¢â‚¬â€ Prohibited by Default or Out of Stage 4 Scope

#### Destructive NLP preprocessing Ã¢â‚¬â€ prohibited by default

- Lowercasing
- Stemming
- Lemmatization
- Stop-word removal
- Global punctuation removal
- Spell-correction or dictionary-based word replacement
- Reformatting numbers or dates, such as `1,000` to `1000`
- Indiscriminate non-ASCII or Unicode removal

#### Concealing extraction damage Ã¢â‚¬â€ prohibited

- Removing U+FFFD REPLACEMENT CHARACTER to conceal extraction damage.
- Deleting or discarding content simply because diagnostics classify it
  as low-quality, suspicious or an OCR candidate.

#### Structural transformations Ã¢â‚¬â€ out of scope for Stage 4

- Paragraph reconstruction.
- Cross-page continuity reconstruction.
- Repeated header/footer removal based on cross-page detection.
- Page-number removal based on cross-page comparisons.
- Structural layout inference.

Modifying raw extraction is prohibited by the foundational preservation
contract and is not treated as an ordinary transformation category.

## 5. Evidence and Validation Framework

Every cleaning rule must have an evidence entry declaring its validation
level, scope, results, limitations and validation separation.

### Validation Levels

| Level | Definition |
|---|---|
| L0 | Synthetic fixtures only, with positive and negative cases |
| L1 | L0 plus validation on real pages from one corpus document |
| L2 | L1 plus validation across multiple corpus documents with different layouts |
| L3 | Retrieval impact measured, for example using multilingual E5 |

These are evidence levels, not universal safety ratings.

Claims must remain within the evidence actually established.

Evidence entries must report relevant counts, including pages evaluated,
documents involved, pages affected and observed matches where applicable.

Examples of reporting format (illustrative, not actual results):

- L0: 12 fixtures, 6 positive and 6 negative.
- L1: 8 pages of 1 document evaluated, 3 pages affected.
- L2: 24 pages across 3 documents evaluated, 7 observed matches.
- L3: Retrieval evaluation completed using a documented dataset and metrics.

### Rule Scope

Each rule must declare:

- Scripts or character ranges covered, where applicable.
- Document and layout types evaluated.
- Validated scope.
- Excluded or unvalidated scope.
- Activation scope.
- Known limitations.

Rules must not operate outside their declared scope.

A rule validated only on English or Latin-script text must not
automatically operate on Devanagari or other unvalidated scripts.

### Minimum Evidence Requirements

| Category | Minimum requirements |
|---|---|
| Category A | L0 plus full local corpus validation, including unintended changes to tables, lists and other sensitive formatting |
| Category B | L0 plus at least L1 evidence; activation restricted to validated scope |
| Retrieval-benefit-dependent rules | L3 before activation; otherwise disabled |

### Independent Validation

- Pages used to develop or tune a rule must not be its sole validation evidence.
- Validate using different pages or documents where possible.
- Evidence entries must disclose the validation separation.
- Small-corpus limitations must be explicitly documented.
- Validation must not imply broader reliability than the evidence supports.

## 6. Mandatory Testing and Preservation Requirements

Every rule must have:

- At least one positive synthetic fixture.
- At least one negative synthetic fixture.
- Focused preservation tests.
- Rule-level idempotence validation.
- Declared scope and limitations.
- Evidence and validation records.

The complete pipeline must also be tested in its fixed execution order.

### Idempotence

Cleaning must satisfy:

`C(C(x)) == C(x)`

The second pass must report zero changes for every rule.

Rule-level and pipeline-level idempotence are mandatory.

Rules that interact must be investigated and resolved through deliberate
rule ordering or redesign.

### Preservation

Tests must verify, as applicable:

- Devanagari and accented characters remain intact.
- Other validated scripts and legitimate Unicode characters are preserved.
- Numbers, dates and identifiers are not damaged.
- Legitimate punctuation and symbols are not indiscriminately removed.
- Non-whitespace characters remain equivalent except for explicitly
  documented and permitted changes.
- Raw extraction remains unchanged.
- Page mapping remains intact.

Idempotence alone is not sufficient evidence of correctness.

### Synthetic and Real-Corpus Testing

- Synthetic fixtures provide controlled positive, negative and preservation cases.
- Real PDFs must be validated locally to detect unexpected interactions.
- Private or non-redistributable PDF-derived text must not be committed.
- Property-based testing (for example, Hypothesis) remains optional and
  requires justification before adding a dependency.

## 7. Audit, Traceability and Reproducibility

Cleaning must eventually support per-rule, per-page audit records,
including:

- Page identifier.
- Rule identifier.
- Rule and pipeline version.
- Characters before and after.
- Net character-count delta.
- Actual changes metric where meaningfully measurable.
- Execution status.

Net character-count delta must not be interpreted as the number of
characters modified.

Detailed audit architecture will be defined in Stage 4.7.

## 8. Stage 4 and Stage 5 Boundary

### Stage 4

- Character-level cleaning.
- Single-page text cleaning.
- Within-page whitespace cleanup.
- Carefully controlled transformations that do not require structural inference.

### Stage 5

Initially owns:

- Paragraph reconstruction.
- Cross-page continuity.
- Repeated headers and footers detected across pages.
- Page-number removal through cross-page comparisons.
- Structural layout inference.

The boundary may be revisited if evidence warrants it and the policy
is amended.

### Deferred Hyphenation Evidence Question

The scope of hyphen-joining evidence remains unresolved until Stage 4.5.

Possible evidence sources include same-page evidence, vocabulary or
dictionary evidence, and document-wide evidence.

Document-wide evidence may require Stage 5 processing. No decision is
made in this policy draft.

## 9. Governance

- New transformations enter Category B at most.
- New transformations require documented evidence and a policy amendment.
- Moving a transformation into a more permissive category requires
  documented evidence and a policy amendment.
- Policy amendments require a version increment and a changelog entry.
- Implemented cleaning pipeline versions must record the policy version
  they follow.
- No informal category changes are permitted during implementation.

## 10. Changelog

| Version | Status | Changes |
|---|---|---|
| 0.1 | Draft | Initial cleaning policy; preservation contract, transformation categories, evidence framework, testing, scope, governance and Stage 4/5 boundary |
| 0.2 | Draft | Moved repeated horizontal space collapse to Category B following corpus investigation; global collapse remains unapproved |
| 0.3 | Draft | Implemented and validated the trailing-whitespace cleaning rule with synthetic tests and read-only corpus validation |
| 0.4 | Draft | Added production newline normalization before trailing-whitespace removal; documented synthetic tests and read-only corpus validation |
| 0.5 | Draft | Documented Stage 4 batch evidence, preservation decisions and deferred transformations |
| 0.6 | Draft | Expanded Validation Limitations (multilingual evidence, validation independence, newline evidence). No cleaning rule, test logic or approved transformation changed. |
| 0.7 | Draft | Anonymized corpus document filenames in policy evidence and corrected minor wording. No cleaning rule or test logic changed. |
| 0.8 | Draft | Added five-PDF evidence refresh; no rule or pipeline change |
| 0.9 | Draft | Recorded visual and font evidence for PDF formula glyphs; no cleaning rule or pipeline change |

## 11. Stage 4.1 Corpus Findings

Findings are limited to the PDFs and pages inspected during Stage 4.1.

- Four PDFs were examined.
- The measured corpus contained 32 pages.
- 48,659 extracted characters were measured across the corpus.
- The scanned sample contained image-only pages with no extracted text.
- Private-use character U+F0B7 appeared 98 times in the academic PDF.
- No U+FFFD replacement characters were found in the measured corpus.
- Legitimate non-ASCII characters, punctuation, symbols and Japanese
  text were observed.
- Broken-word fragments and whitespace irregularities were observed.
- These findings do not establish the behaviour of PDFs outside the
  inspected corpus.

Stage 4.1 findings are evidence for investigation, not automatic
permission to apply cleaning transformations.

### Stage 4.3.16 Ã¢â‚¬â€ U+F0B7 Structural Investigation

- U+F0B7 was observed 98 times, exclusively in `Corpus Document D`.
- 57 occurrences appeared on marker-only lines; 41 appeared alongside text.
- All 57 marker-only cases were followed by nonblank content within the same PDF text block.
- Spatial analysis supports a bullet-marker interpretation, but does not conclusively establish the original visual layout.
- Decision: preserve U+F0B7. No replacement or cleaning transformation was activated.

The investigation supports a likely list-marker interpretation, but the
character remains unchanged because the original visual structure cannot
be conclusively established from the extracted-text evidence alone.

### Stage 4.3.17 Ã¢â‚¬â€ Quotation Marks and Dash Investigation

Corpus inventory:
- Curly double quotation marks: 49 (24 left, 25 right).
- Curly single quotation marks: 6 (all right single quotes).
- En dashes: 14.
- Em dashes: 2.

Adjacency investigation:
- Double quotes: 49 total; 48 letter-adjacent and 26 space-adjacent.
- Single quotes: 6 total; 6 letter-adjacent and 1 space-adjacent.
- En dashes: 14 total; 4 letter-adjacent and 14 space-adjacent.
- Em dashes: 2 total; both space-adjacent.
- Adjacency categories overlap and are not mutually exclusive.

These aggregate observations do not establish punctuation extraction
errors or demonstrate retrieval-quality benefits from normalization.

Decision: preserve curly quotation marks, en dashes and em dashes.
No punctuation normalization was activated.

### Stage 4.3.18 Ã¢â‚¬â€ Blank-Line Investigation

Corpus inventory:
- Total blank lines: 661 across 32 pages.
- Pages containing blank lines: 23.
- Blank-line runs: 123.
- Pages with 3 or more consecutive blank lines: 21.
- Maximum consecutive blank lines on a page: 53.
- Corpus Document D accounts for 651 blank lines.

Text-block correlation investigation:
- Total extracted text blocks: 300.
- Pages with multiple text blocks: 25.
- Pages containing blank-line runs and multiple text blocks: 19.
- Pages containing blank-line runs and a positive vertical gap exceeding
  30 points: 2.
- Pages containing blank-line runs without a positive vertical gap exceeding
  30 points: 16.

The 30-point threshold is exploratory and is not a validated structural
separator. The investigation compares page-level blank-line presence with
page-level text-block and vertical-gap characteristics. It does not establish
a one-to-one relationship between individual blank-line runs and text-block
boundaries.

The blank-line distribution is highly uneven across the corpus. These
observations do not establish that blank lines are extraction artifacts,
nor do they justify globally collapsing or removing blank lines.

Decision: preserve blank lines. No blank-line normalization was activated.
Further structural interpretation is deferred to Stage 5.

### Stage 4.3.19 Ã¢â‚¬â€ Leading-Whitespace Investigation

Corpus inventory:
- Total nonblank lines: 1,280.
- Lines containing leading spaces: 60.
- Leading tabs: 0.
- Mixed leading spaces and tabs: 0.
- Total leading space characters across affected lines: 741.

Per-document distribution:
- `Corpus Document A`: 38 indented lines across 610 nonblank lines.
- `Corpus Document B`: 0 indented lines across 109 nonblank lines.
- `Corpus Document C`: 0 extracted nonblank lines.
- `Corpus Document D`: 22 indented lines across 561 nonblank lines.

Indentation distribution:
- 1-4 spaces: 49 lines.
- 5-20 spaces: 1 line.
- 21-50 spaces: 8 lines.
- 51+ spaces: 2 lines.

Content-length distribution after indentation:
- Short (<=40 characters): 36 lines.
- Medium (41-100 characters): 24 lines.
- Long (>100 characters): 0 lines.

Text-block correlation investigation:
- 59 indented lines occur on pages with multiple text blocks.
- 1 indented line occurs on a page with a single text block.
- 0 indented lines occur on pages without text blocks.

This is a page-level correlation only. It does not establish that individual indented lines belong to specific text blocks or that indentation represents a particular structural element. Indentation patterns may reflect document layout or extraction behavior, and aggregate diagnostics alone cannot determine their semantic meaning.

Decision:
- Preserve leading whitespace.
- No leading-whitespace normalization is activated.
- Removing leading whitespace globally is not justified by the current corpus evidence.
- Structural interpretation is deferred to Stage 5.

### Stage 4.3.20 Ã¢â‚¬â€ Broken-Word Boundary Investigation

Candidate boundary inventory:
- PDFs examined: 4.
- Pages examined: 32.
- ASCII hyphen candidates: 126 across 9 page occurrences.
- Unicode hyphen candidates: 0.
- Non-breaking hyphen candidates: 0.
- Figure dash candidates: 0.
- En dash candidates: 0.
- Em dash candidates: 0.
- Soft hyphen candidates: 0.

Per-document ASCII hyphen candidate distribution:
- `Corpus Document A`: 122 candidates across 5 pages.
- `Corpus Document B`: 0 candidates.
- `Corpus Document C`: 0 candidates.
- `Corpus Document D`: 4 candidates across 4 pages.

The diagnostic counted line boundaries where the preceding line ended with a candidate hyphen character and the following nonblank line began with a letter. This is a candidate indicator only, not confirmation of word splitting. The scan does not establish whether each hyphen is a line-break artifact, a legitimate hyphenated word, or another meaningful use.

Decision:
- Preserve all candidate hyphenated text.
- No hyphen removal or broken-word joining transformation is activated.
- Individual boundary classification, synthetic fixtures and joining-rule validation are deferred to Stage 4.5.
- Candidate counts alone do not justify text reconstruction.

## 12. Privacy and Public-Repository Constraints

- Private or non-redistributable PDF text must not enter Git.
- Synthetic fixtures must be used for committed unit tests.
- Extracted text, diagnostics and temporary files must be excluded from public-repository commits unless they are safe to share.

## 13. Stage 4.4 - Combined Cleaning Rule: Production Implementation and Validation

### Implementation

The production cleaning transformation is implemented in:

`src/multilingual_rag/ingestion/text_cleaner.py`

The public function is:

`clean_text(text: str) -> str`

The cleaner applies the following transformations in order:

1. Normalize CRLF and lone-CR line endings to LF.
2. Remove trailing ASCII spaces and tabs before LF boundaries and at end-of-text.

The implementation does not modify raw PDF extraction output.

The cleaner is a pure text transformation. It does not open PDFs, read files, write files, modify extraction metadata, or modify page diagnostics.

### Transformation Scope

- Normalize CRLF and lone CR to LF.
- Preserve existing LF line endings.
- Remove trailing ASCII spaces and tabs at line boundaries and end-of-text.
- Preserve leading whitespace.
- Preserve internal spaces and tabs.
- Preserve blank lines and line counts in the tested cases.
- Preserve Unicode text, symbols, punctuation, numbers and content.
- Do not perform other normalization.
- U+2028 and U+2029 mappings remain unimplemented.
- No paragraph reconstruction, page-structure reconstruction or cross-page joining is performed.

### Synthetic Test Validation

The production cleaner is tested in:

`tests/test_text_cleaner.py`

Latest focused validation:
- Consolidated cleaner test suite: 72 passed.
- Behavior, preservation and idempotence coverage is maintained in the consolidated test file.

Coverage includes CRLF, lone CR and LF, mixed line-ending sequences, whitespace boundaries, indentation preservation, internal whitespace, blank lines, table and list text, multilingual text, Unicode whitespace and out-of-scope line separators.

Idempotence was verified for the tested inputs:

`clean_text(clean_text(text)) == clean_text(text)`

### Corpus Validation

A read-only scan reused the existing PDF extraction API with `sort=False` and the production cleaner against the existing corpus.

| Metric | Result |
|---|---:|
| PDF files processed | 4 |
| Total pages processed | 32 |
| Pages changed by trailing-whitespace removal | 29 |
| Character delta from trailing-whitespace removal | -2,004 |
| Character delta from newline normalization | 0 |
| Pages processed by newline normalization | 32 |
| Pages processed by trailing-whitespace removal | 32 |
| Extraction errors | 0 |
| CRLF occurrences (previous corpus scan) | 0 |
| Lone-CR occurrences (previous corpus scan) | 0 |
| LF occurrences (previous corpus scan) | 1,941 |
| Pages containing CRLF (previous corpus scan) | 0 |
| Pages containing lone CR (previous corpus scan) | 0 |
| Line-count mismatches (previous corpus scan) | 0 |
| Idempotence failures (previous corpus scan) | 0 |
| Page-count mismatches (previous corpus scan) | 0 |

The measured character difference reflects trailing-whitespace removal in this corpus. The corpus contained no CRLF or lone-CR line endings; therefore, the real-corpus scan does not demonstrate a corpus impact from newline normalization.

Synthetic tests demonstrate the newline normalization behavior, including mixed line-ending cases.

The scan did not write cleaned text to documents, modify PDF files or replace raw extraction output. No extracted text or page snippets were included in the scan output.

Validation is limited to the existing four-PDF, 32-page corpus and the tested synthetic cases. It does not establish independent or broad validation across PDF layouts.

### Decision and Status

- Newline normalization is implemented in the production cleaner.
- Trailing-whitespace removal remains implemented in the production cleaner.
- The focused synthetic behavior and idempotence tests passed.
- Read-only corpus validation passed the measured preservation and idempotence checks.
- The corpus showed measurable trailing-whitespace cleaning impact, but no CRLF or lone-CR normalization impact.
- Raw extraction remains unchanged and authoritative.
- U+2028 and U+2029 mappings remain inactive.
- No additional cleaning transformations were activated.

The combined cleaning implementation and its current validation are documented. Further transformations require their own evidence, tests, validation and policy approval.

## 14. Stage 4.5 - Batch Evidence and Transformation Decisions

### Scope and Evidence

A read-only aggregate scan was conducted using the existing PDF
extraction API with `sort=False`.

- PDFs examined: 4.
- Total pages examined: 32.
- No extracted text, snippets or page content were printed.

### Candidate Findings

| Candidate | Evidence | Decision |
|---|---|---|
| Ligatures U+FB00-U+FB06 | 0 occurrences | No rule activated |
| Soft hyphen U+00AD | 0 occurrences | No rule activated |
| NBSP U+00A0 | 0 occurrences | No rule activated |
| U+2028/U+2029 | 0 occurrences | No rule activated |
| Zero-width candidates | 0 occurrences | No rule activated |
| Replacement character U+FFFD | 0 occurrences | No rule activated |
| NFC normalization | 0 changed pages | No rule activated |
| Non-ASCII Zs spaces | 0 occurrences | No rule activated |
| Control/format candidates | 0 occurrences | No rule activated |
| U+F0B7 bullet candidate | 98 occurrences across 15 pages | Preserve |
| Repeated horizontal whitespace | 181 matches across 19 pages | Preserve; no global collapse |
| Whitespace-only source lines | 661 | Preserve line structure |

### Approved Cleaning Scope

The existing production cleaner remains unchanged:

- Normalize CRLF and lone CR to LF.
- Remove trailing ASCII spaces and tabs at line boundaries
  and end-of-text.
- Preserve leading and internal whitespace.
- Preserve bullets, symbols and layout-sensitive whitespace.
- No additional Unicode transformations are activated.

### Deferred Transformations

- Global repeated-space or tab collapsing.
- Bullet removal, replacement or reconstruction.
- Broken-word and hyphen joining.
- Paragraph, page-layout or structural reconstruction.
- Header/footer identification and removal.
- Other Unicode transformations without evidence and approval.

### Validation Limitations

The evidence is limited to the existing four-PDF, 32-page corpus.
Zero occurrences do not establish that a transformation is universally
unnecessary. Future corpora may justify additional investigation.

Multilingual preservation tests use synthetic fixtures. The current
corpus does not provide extracted real Devanagari text for validating
preservation behaviour on real extracted multilingual content.

The L1 corpus validation uses the same corpus that informed the cleaning
investigation. It is not an independent validation corpus; consequently,
the results should not be interpreted as independent generalization
evidence.

The newline-normalization rule has no real-corpus occurrences (no CRLF
or lone CR were found); its validation is synthetic only.

Neither raw extraction output nor the source PDFs were modified during
the cleaning-policy investigations.

## 15. Five-PDF Evidence Refresh - 2026-11-30

### Scope and Method

A read-only aggregate scan was conducted using the existing PDF extraction
API with `sort=False`. The existing extraction and cleaning pipeline was
not modified.

- PDFs examined: 5.
- Total pages examined: 42.
- Raw extracted characters: 92,328.
- Cleaned characters: 90,322.
- Extraction sort: `False`.
- Cleaning pipeline version at scan time: `1.0.0`.
- Cleaning policy version at scan time: `0.7`.
- Evidence level: L1. This is the same corpus that informed the
  investigation; it is not independent validation.

The policy amendment records the evidence and does not introduce a new
cleaning transformation.

### Candidate Findings

| Candidate | Evidence | Decision |
|---|---|---|
| Ligatures U+FB00-U+FB06 | 1 occurrence total (U+FB01 only), on 1 page; present in raw and cleaned text | Preserve; no expansion rule activated |
| Soft hyphen U+00AD | 0 occurrences | No rule activated |
| NBSP U+00A0 | 0 occurrences | No rule activated |
| Line separators U+2028/U+2029 | 0 occurrences | No rule activated |
| Zero-width candidates | 0 occurrences | No rule activated |
| Replacement character U+FFFD | 0 occurrences | No rule activated |
| Non-ASCII Zs spaces | 0 occurrences | No rule activated |
| NFC normalization | 0 changed pages | No rule activated |
| U+0002 control character | 2 occurrences on 1 page; present in raw and cleaned text | Preserve; visually confirmed as multiplication signs in the inspected PDF formula; no transformation activated |
| Other format candidates | 0 occurrences | No rule activated |
| U+F0B7 bullet candidate | 98 occurrences across 15 pages; present in raw and cleaned text | Preserve |
| Repeated horizontal whitespace | Raw: 181 matches across 19 pages; cleaned: 94 matches across 15 pages | Existing trailing-whitespace rule only; no global collapse |
| Whitespace-only source lines | Raw: 661; cleaned: 0 | Existing trailing-whitespace rule only; preserve line structure |

The single U+FB01 occurrence was found in extracted text corresponding
to the word "figure". No ligature expansion is approved by this observation.

The formula passage contains extracted characters U+00BC, U+0002 and
U+00FE. All three were found in spans using the same PDF font:
`JqnhknAdvP4C4E74`. Inspection of the original PDF rendering visually
confirmed the formula as F1 = 2 × P × R / (P + R). In this inspected
formula, the extracted characters correspond to `=`, `×` and `+`,
respectively. This is evidence of a font-specific extraction mapping
issue in this PDF; it does not establish a universal Unicode mapping.
Preserve the extracted characters in the current cleaner. No replacement
or font-aware transformation is approved by this evidence alone.

### Approved Cleaning Scope

The existing production cleaner remains unchanged:

- Normalize CRLF and lone CR to LF.
- Remove trailing ASCII spaces and tabs at line boundaries
  and end-of-text.
- Preserve leading and internal whitespace.
- Preserve bullets, symbols, ligatures and control characters.
- No additional Unicode transformations are activated.

The decrease in repeated horizontal whitespace and whitespace-only lines
is attributable to the existing trailing ASCII whitespace removal rule.
It is not evidence for global whitespace collapsing.

### Stage 6 Chunking Cross-Reference

Stage 6 uses `cleaned_text` as its source and bridges source-character
gaps between adjacent tokenizer-offset windows. This ensures that source
characters not assigned tokenizer offsets, including the observed U+0002
characters, remain represented in chunk text. This is chunk-boundary
handling, not a text-cleaning transformation.

### Resolved Evidence Follow-Up

- The original PDF rendering was inspected at the two U+0002 positions.
- Both U+0002 occurrences, and the extracted U+00BC and U+00FE characters
  in the formula, use font `JqnhknAdvP4C4E74`.
- The rendered formula confirms the intended symbols as `=`, `×` and `+`.
- This resolves the source-glyph question for the inspected formula only.
- The current cleaner continues to preserve these extracted characters.
  Any font-aware mapping requires separate evidence, tests and approval.

### Validation Limitations

This is L1 evidence from the same five-PDF corpus used for the
investigation; it is not an independent validation corpus. The results
must not be interpreted as independent generalization evidence.

Zero occurrences do not establish that a transformation is universally
unnecessary. Future corpora may justify additional investigation.

The scan did not modify source PDFs or extracted text. The cleaner's
approved transformations and pipeline version remain unchanged.
