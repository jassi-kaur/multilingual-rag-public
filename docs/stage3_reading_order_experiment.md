# PDF Reading-Order Experiment

## Objective

Compare PyMuPDF text extraction using `sort=False` and `sort=True` to evaluate their reading-order behavior across different PDF page layouts.

## Experiment Setup

- **Library:** PyMuPDF
- **PDF:** Local multi-layout sample (not included in the public repository)
- **Pages evaluated:** 6
- **Methods compared:** `page.get_text("text", sort=False)` and `page.get_text("text", sort=True)`

## Observations

| Page | Layout | Observation |
|---|---|---|
| 1 | Two-column dictionary entries | `sort=True` improved the visual alignment of entries and definitions, but neither setting guaranteed semantic reading order. |
| 2 | Journal layout | `sort=False` was relatively sequential. `sort=True` introduced some column-related displacement and interleaving. |
| 3 | Menu / spanning layout | Both settings extracted headings and menu entries, but the layout made semantic ordering ambiguous. |
| 4 | Five-column article | Both settings produced fragmented text. `sort=True` did not reconstruct a reliable reading sequence. |
| 5 | Complex multi-column layout | Both settings struggled. `sort=True` showed substantial interleaving. |
| 6 | Explanatory prose | Text was reasonably readable with both settings. |

## Conclusion

Neither sorting setting consistently reconstructs the correct semantic reading order across different PDF layouts.

`sort=True` can improve extraction order for some layouts, but may also introduce interleaving in complex multi-column documents.

`sort=False` will remain the default extraction setting for the current PDF extractor. This preserves the baseline extraction behavior while avoiding a premature assumption that geometric sorting always produces better results.

This decision is provisional and will be revisited during later document-structure and chunking stages.

## Decision

- Retain `sort=False` as the default.
- Do not modify the PDF extractor based on this experiment alone.
- Revisit reading-order improvements during later ingestion stages.
