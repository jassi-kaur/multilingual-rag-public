# Stage 5: Structure and Page-Boundary Policy

**Status:** Implementation and policy closeout
**Pipeline area:** PDF ingestion and structural extraction
**Depends on:** Stage 3 diagnostics and Stage 4 text cleaning

## 1. Purpose and Scope

Stage 5 establishes how PDF page structure and page boundaries are represented during ingestion.

Its objectives are to:

- Preserve the original extracted page text.
- Capture the PDF block, line, and span hierarchy as supplementary structural information.
- Record reading-order behavior without assuming one ordering is correct for every layout.
- Establish evidence-based boundaries for paragraph reconstruction, repeated headers and footers, hyphenation, bullets, and cross-page continuity.
- Preserve page-level information for future chunking and provenance.

Stage 5 does not attempt to reconstruct every PDF as a fully semantic document. PDF layouts vary, and geometric or typographic properties alone cannot reliably establish semantic meaning.

## 2. Structural Extraction Contract

The structural representation is extracted separately from the page text.

The current implementation uses:

    page.get_text("dict", sort=sort)

The returned hierarchy is represented as:

- Page
  - Structure
    - Blocks
      - Text block
        - Lines
          - Spans
      - Non-text block

### 2.1 Text blocks

Each text block records:

- block_index
- block_type
- bbox
- lines

Each line records:

- line_index
- bbox
- spans

Each span records:

- text
- font
- size
- flags
- color
- bbox

Bounding boxes are converted to lists to keep the structure JSON-friendly.

### 2.2 Non-text blocks

Non-text blocks retain:

- block_index
- block_type
- bbox

They do not receive artificial line or span data.

### 2.3 Preservation rules

- Preserve the order returned by PyMuPDF.
- Preserve the original block, line, and span hierarchy.
- Do not infer headings, paragraphs, tables, or semantic sections from this hierarchy.
- Do not reconstruct authoritative page text from spans.
- Keep structural span text separate from the cleaned page-text representation.

The structural representation supplements the extracted page text; it does not replace it.

## 3. Reading Order and Sorting

The extractor exposes a sort parameter, which defaults to False.

The same value is passed to both page-text and structural extraction:

    page.get_text("text", sort=sort)
    page.get_text("dict", sort=sort)

This keeps the selected sorting configuration consistent across both representations.

### 3.1 Evidence

Comparisons of sort=False and sort=True showed differences in block ordering:

- In the six-page multi-column fixture, ordering differed on pages 1-5.
- In the ten-page research-paper fixture, ordering differed on all ten pages.
- The inspected documents contained mixed layouts, including columns, full-width content, landscape pages, images, captions, tables, and references.

### 3.2 Policy

- Do not assume sort=True is universally superior.
- Do not assume the original PDF block order always represents ideal reading order.
- Preserve the selected sorting configuration in extraction metadata.
- Do not implement a simplistic left-column/right-column split based only on horizontal position.
- Treat reading order as a document-layout concern that may require later, evidence-based processing.

The current implementation records the selected ordering. It does not perform semantic reading-order reconstruction.

## 4. Paragraph Reconstruction

A PyMuPDF text block is not necessarily a paragraph.

A block may contain multiple paragraphs, while a logical paragraph may be split across blocks. Titles, captions, lists, and other layout elements can also have different structural boundaries.

### Policy

- Preserve the original block and line hierarchy.
- Do not equate blocks with paragraphs.
- Do not merge blocks automatically based only on their bounding boxes.
- Do not infer paragraphs solely from font size, spacing, or indentation.
- Keep paragraph reconstruction separate from extraction.

Paragraph reconstruction is not implemented in the current Stage 5 structural extractor.

## 5. Repeated Headers, Footers, and Page Numbers

### 5.1 Evidence

The inspected fixtures contained repeated running headers and footer-like text. However, page-edge content was not consistently decorative:

- Some first-page content contained titles, authors, correspondence, and licensing information.
- Some bottom-of-page content contained substantive material, including references, figure captions, tables, and acknowledgements.
- Landscape pages and unusually large blocks made fixed vertical-position thresholds unreliable.

### 5.2 Policy

Repeated text across pages is stronger evidence of a running header or footer than position alone.

Future detection should consider:

- Repetition across multiple pages.
- Normalized text patterns.
- Page-number variation.
- Position as supporting evidence, not as the sole decision criterion.
- First-page exceptions and document-specific content.

Do not automatically remove text merely because it appears near the top or bottom of a page.

Page-number detection and removal are not implemented in the current extractor. Original page text must remain available even if a future filtered representation is introduced.

## 6. Hyphenation and Bullet Handling

### 6.1 Hyphenation

The corpus inspection identified possible line-break hyphenation candidates, but not every hyphen indicates a broken word.

Examples of meaningful compounds include:

- error-free
- literature-based
- long-standing
- open-source
- PDF-to-text

Other observed cases included apparent line-break splits such as ac- followed by celerate.

#### Policy

- Preserve the original extracted text.
- Treat a candidate as a possible line-break split only when it occurs at a line boundary within the same block and has compatible surrounding structure.
- Require strong evidence before joining a split word.
- Preserve meaningful compounds and uncertain cases.
- Do not join words across unrelated blocks or page boundaries automatically.
- Keep candidate detection separate from text modification.

Automatic hyphen joining is not implemented.

### 6.2 Bullets and symbols

The corpus inspection found:

- U+2022 BULLET in some documents.
- U+F0B7 in another document, observed in a Symbol font context.

Bullet characters may appear on separate lines or alongside list text. Wrapped continuation lines may not repeat the bullet.

#### Policy

- Preserve the original characters during extraction.
- Recognize only observed, contextually supported bullet patterns in future processing.
- Do not globally replace private-use characters such as U+F0B7.
- Do not assume every bullet-like character represents a list item.
- Do not reconstruct complete list semantics from bullet characters alone.

Automatic bullet normalization and list reconstruction are not implemented.

## 7. Cross-Page Continuity

The extractor stores each page independently and retains its page number.

Corpus inspection did not establish a confirmed cross-page word split that requires automatic joining. Page adjacency can also connect unrelated sections, especially around supplementary material, references, or other document divisions.

### Policy

- Preserve page boundaries during extraction.
- Do not automatically join text across pages.
- Do not assume consecutive pages always belong to one continuous semantic section.
- Allow a future chunking stage to consider cross-page content when justified by document structure.
- If a future chunk spans pages, preserve its start-page and end-page information.
- Retain page-level provenance even when content is combined into a chunk.

Cross-page joining is not implemented in Stage 5.

## 8. Raw Text, Cleaned Text, and Inferred Structure

The extraction output maintains separate representations:

| Representation | Purpose |
|---|---|
| text | Original page text returned by PyMuPDF |
| cleaned_text | Page text processed by the Stage 4 cleaning pipeline |
| cleaning | Audit information about cleaning operations |
| structure | Supplementary block, line, and span hierarchy |
| page_number | Original one-based page position |

The Stage 4 cleaner operates on the extracted page text. It does not independently clean or rewrite structural spans.

### Policy

- Preserve original extracted text.
- Keep cleaned text separate from original text.
- Keep structural extraction separate from both.
- Do not silently replace the original representation with inferred or reconstructed text.
- Record future transformations and their provenance explicitly.

This separation supports debugging, reproducibility, and comparison of future extraction or cleaning approaches.

## 9. Implications for Future Chunking

Stage 5 prepares structural and page-level information for the later chunking stage.

Future chunking should consider:

- Page boundaries and page numbers.
- Available block and line boundaries.
- Paragraph boundaries only when reliably established.
- Reading-order limitations in multi-column and mixed-layout documents.
- Preservation of meaningful lists and section relationships where supported by evidence.
- Start-page and end-page metadata for chunks spanning multiple pages.

The presence of structural metadata does not guarantee that every block is a suitable chunk.

Chunking, semantic heading detection, table reconstruction, and advanced layout analysis remain outside the current Stage 5 implementation.

## 10. Deferred Work

The following are explicitly deferred:

- Semantic paragraph reconstruction.
- Full heading and section detection.
- Automatic repeated-header and footer removal.
- Automatic page-number removal.
- Automatic hyphen joining.
- Cross-block and cross-page text joining.
- Complete bullet and list reconstruction.
- Table reconstruction.
- Heavyweight layout-analysis libraries.
- Semantic reading-order reconstruction.

Any future implementation must be supported by corpus evidence, have a clearly defined output contract, and include focused tests.

## 11. Validation and Implementation Status

### 11.1 Implemented

- Separate structural extraction using PyMuPDF dictionary representation.
- Preservation of block, line, and span hierarchy for text blocks.
- Preservation of non-text block type and bounding box.
- JSON-friendly bounding-box representation.
- Consistent sort configuration for page text and structural extraction.
- Integration of structural output into each extracted page.
- Preservation of original page text and separate cleaned text.
- Tests for hierarchy, multiple spans, non-text blocks, sorting, integration, and structural extraction failure.

### 11.2 Verified during implementation

- Focused extractor tests: 15 passed.
- Manifest tests: 57 passed.
- Full regression suite: 153 passed before the final cleanup and review steps.

A final regression run is still required after closeout review.

### 11.3 Not implemented

The deferred features in Section 10 are policy decisions and future work, not capabilities of the current extractor.

---

**Stage 5 policy principle:** Preserve source evidence first. Add structural interpretation only when supported by evidence, keep inferred representations separate, and retain page-level provenance throughout the ingestion pipeline.
