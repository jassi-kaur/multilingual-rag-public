# Stage 3.8: Hindi-to-English retrieval inspection

Date: 29 December 2026
Scope: public corpus only (31 chunks of one CC BY paper)
Model: intfloat/multilingual-e5-small, exact NumPy retrieval

## Method

Five practice questions, each in Hindi and English, with expected pages. The measure is the rank of the first chunk from an expected page. This is a rough proxy, not evidence coverage.

## Results

| Question topic | Expected pages | Hindi rank | English rank |
|---|---|---|---|
| Text extraction | 1, 2 | 2 | 1 |
| Software verification | 9 | 3 | 1 |
| Precision, Recall and F1 formulas | 4 | 27 | 8 |
| Stitching text blocks | 3 | 1 | 1 |
| Comparison with PDF2Text | 5 | 3 | 1 |

| Language | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Hindi | 1 of 5 | 4 of 5 | 4 of 5 |
| English | 4 of 5 | 4 of 5 | 4 of 5 |

## Observations

- Scores are close together, so small differences change the order.
- Reference-list chunks ranked high for some Hindi queries.
- The formula question ranked poorly in both languages. The extracted text of page 4 lost the equals signs, but this has not been shown to be the cause.

## Limitations

- Five practice questions are too few for any general conclusion.
- These questions are not part of the Stage 3.9 evaluation set.
- One document and one embedding model.
