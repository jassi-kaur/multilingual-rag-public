# PDF Page Diagnostics

## Objective

Identify pages that may require manual review or future OCR processing during PDF ingestion. Diagnostics are heuristic signals and do not modify, discard, or automatically OCR pages.

## Classification Rules

| Classification | Current rule |
|---|---|
| `TEXT` | The page contains at least one extracted text character after stripping surrounding whitespace. |
| `IMAGE-ONLY` | The page has no extracted text and at least one detectable image. |
| `BLANK` | The page has no extracted text and no detectable images under the current checks. |

## Diagnostic Signals

- **Character count:** Number of characters in extracted text after surrounding whitespace is stripped.
- **Low text:** Character count is below the configurable threshold (default: 100).
- **Contains images:** Indicates whether `page.get_image_info()` detects image information.
- **OCR candidate:** True only when the page has zero extracted characters and detectable image information.
- **Review recommended:** True when the page is below the text threshold or classified as `IMAGE-ONLY` or `BLANK`.

The default threshold of 100 characters is a provisional heuristic, not a validated quality standard. A short page may contain legitimate content.

## Limitations

- **Hidden OCR text layers:** Scanned pages containing embedded OCR text may be classified as `TEXT`. Diagnostics do not determine whether extracted text originated from native text or an OCR layer.
- **Mixed text and image content:** Pages containing both extracted text and images are classified as `TEXT`. They are not flagged as OCR candidates by the current rule, even if images contain substantial content that is not represented in the extracted text.
- **Image coverage:** Image detection does not measure image coverage of the page. The current implementation does not distinguish a small image from a page-sized scan.
- **Vector and other page content:** `BLANK` means no extracted text and no detectable images under the current checks. It does not guarantee that the page is visually blank; vector graphics or other content may still exist.
- **Text quality:** Character count does not evaluate correctness, readability, language, semantic completeness, or reading order.

## Handling Policy

- Diagnostic flags are review signals, not automatic quality decisions.
- Pages are not discarded based on diagnostics.
- OCR is not automatically triggered.
- Reading-order problems are evaluated separately.
- Thresholds and diagnostic rules may be revised as the ingestion pipeline evolves.

## Current Scope

Diagnostics are integrated into PDF extraction and recorded per page. Further OCR assessment, image coverage analysis, and extraction-quality improvements remain future pipeline work.
