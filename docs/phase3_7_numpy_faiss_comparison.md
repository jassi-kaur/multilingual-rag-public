# Stage 3.7: NumPy and FAISS comparison

Date: 29 December 2026
Result: PASS (public and full scopes)

## Method

- NumPy exact retrieval (float64 dot products) compared with a persisted FAISS IndexFlatIP, on the same corpus vectors.
- Three query sets: every stored passage vector, 1000 random unit vectors (seed 42), and 5 English plus 5 Hindi generic questions.
- The generic questions are numerical probes only. They are not evaluation data.
- Near tie: a NumPy score gap of at most twice the largest measured score difference, capped by the tolerance.
- A ranking difference outside near ties counts as genuine and fails the run.

## Public-scope results (31 vectors)

| Measure | Stored vectors | Random vectors | Generic questions |
|---|---|---|---|
| Queries | 31 | 1000 | 10 |
| Largest score difference | 1.30e-07 | 3.26e-08 | 1.08e-07 |
| Mean score difference | 3.51e-08 | 5.54e-09 | 3.24e-08 |
| Smallest nonzero adjacent gap | 2.31e-06 | 1.80e-08 | 1.56e-06 |
| Exact ties | 0 | 0 | 0 |
| Full-ranking agreement | 100% | 100% | 100% |
| Top-1, 3, 5, 10 agreement (same order) | 100% | 100% | 100% |
| Ranking mismatches | 0 | 0 | 0 |

## Full-scope result

The full local corpus passed the same three checks. Its detailed report is kept local.

## Tolerance

The accepted score difference is 1e-6. It was first used in the integration tests and is kept after measurement: it is about 7.7 times the largest public-scope difference. A larger difference fails the run.

## Near and exact ties

In the random-vector set, at least one adjacent gap was smaller than the near-tie threshold. Rankings still agreed, but identical order is not guaranteed for near ties on other inputs or hardware. No exact ties occurred in these runs; exact tie ordering is covered by synthetic tests.

## Limitations

- Measured on one Windows 11 CPU machine (Python 3.12.10, NumPy 2.5.5, FAISS 1.16.0).
- Small corpus and an exact (flat) index only. Speed was not measured.
- Agreement between backends says nothing about retrieval quality.

## Reproduce

Build the index first if it does not exist, then compare:

```
python -m multilingual_rag.retrieval.faiss_index --scope public
python -m multilingual_rag.evaluation.compare_backends --scope public
```
