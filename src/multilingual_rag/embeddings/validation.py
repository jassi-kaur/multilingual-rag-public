"""Validation utilities for multilingual E5 embedding vectors."""

import numpy as np

from multilingual_rag.embeddings.config import E5Config


# Approved numerical tolerances from Stage 3.4.
VECTOR_RTOL = 1e-6
VECTOR_ATOL = 1e-7
NORM_ATOL = 5e-7

# Compatibility tolerance for existing schema 1.0.0 manifests.
LEGACY_NORM_ATOL = 1e-3


def validate_embeddings(
    embeddings: np.ndarray,
    config: E5Config,
    expected_rows: int | None = None,
    norm_atol: float = NORM_ATOL,
) -> None:
    """Validate embedding shape, dtype, finite values, and row L2 norms.

    Args:
        embeddings: NumPy array containing embedding vectors.
        config: Expected E5 model configuration.
        expected_rows: Optional expected number of embedding rows.
        norm_atol: Maximum permitted absolute deviation of each row's
            L2 norm from 1.0.

    Raises:
        ValueError: If an input has the wrong type or violates a requirement.
    """

    if not isinstance(embeddings, np.ndarray):
        raise ValueError("embeddings must be a NumPy array")

    if not isinstance(config, E5Config):
        raise ValueError("config must be an E5Config instance")

    if expected_rows is not None:
        if not isinstance(expected_rows, int) or isinstance(expected_rows, bool):
            raise ValueError("expected_rows must be an integer or None")

        if expected_rows < 0:
            raise ValueError("expected_rows must be non-negative")

    if (
        not isinstance(norm_atol, (int, float))
        or isinstance(norm_atol, bool)
        or not np.isfinite(norm_atol)
        or norm_atol < 0
    ):
        raise ValueError("norm_atol must be a finite non-negative number")

    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional array")

    if embeddings.shape[0] == 0:
        raise ValueError("embeddings must contain at least one row")

    if expected_rows is not None and embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"embeddings contains {embeddings.shape[0]} rows; "
            f"expected_rows is {expected_rows}"
        )

    if embeddings.shape[1] != config.embedding_dimension:
        raise ValueError(
            f"Each embedding must contain exactly "
            f"{config.embedding_dimension} dimensions"
        )

    if embeddings.dtype != np.dtype(np.float32):
        raise ValueError("embeddings must have dtype float32")

    finite_mask = np.isfinite(embeddings)

    if not finite_mask.all():
        row_index, column_index = np.argwhere(~finite_mask)[0]
        value = embeddings[row_index, column_index]

        raise ValueError(
            "embeddings contains a non-finite value at "
            f"row {row_index}, column {column_index}: {value!r}"
        )

    # Calculate norms in float64 to avoid float32 overflow during validation.
    row_norms = np.linalg.norm(
        embeddings.astype(np.float64),
        axis=1,
    )

    norm_errors = np.abs(row_norms - 1.0)

    failing_rows = np.flatnonzero(norm_errors > norm_atol)

    if failing_rows.size:
        row_index = int(failing_rows[0])
        norm_value = float(row_norms[row_index])

        raise ValueError(
            f"Embedding row {row_index} has L2 norm {norm_value!r}; "
            f"allowed absolute deviation from 1.0 is {norm_atol}"
        )


def vectors_close(
    actual: np.ndarray,
    expected: np.ndarray,
    rtol: float = VECTOR_RTOL,
    atol: float = VECTOR_ATOL,
) -> bool:
    """Compare embedding vectors using Stage 3.4 measured tolerances.

    Uses VECTOR_RTOL=1e-6 and VECTOR_ATOL=1e-7, based on the
    Stage 3.4 batch-size and public-versus-full encoding experiments.

    Raises:
        ValueError: If arrays have incompatible shapes, contain
            non-finite values, or use invalid tolerances.
    """

    if not isinstance(actual, np.ndarray) or not isinstance(expected, np.ndarray):
        raise ValueError("actual and expected must be NumPy arrays")

    if actual.shape != expected.shape:
        raise ValueError("actual and expected must have identical shapes")

    for name, array in (("actual", actual), ("expected", expected)):
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
            array.dtype, np.complexfloating
        ):
            raise ValueError(f"{name} must contain real numeric values")

    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("actual and expected must contain only finite values")

    for name, tolerance in (("rtol", rtol), ("atol", atol)):
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number")

    return bool(np.allclose(actual, expected, rtol=rtol, atol=atol))


def ranking_agreement(
    actual_scores: np.ndarray,
    expected_scores: np.ndarray,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, dict[str, bool]]:
    """Compare top-K rankings using exact score ties and row-index ordering.

    Higher scores rank first. Exact score ties are resolved by ascending
    original row index. No numerical near-tie threshold is applied.

    The K values 1, 3, 5, and 10 follow the Stage 3.4 retrieval
    reproducibility experiment. Results compare both top-K membership
    and ordering.

    Returns:
        A mapping from K to membership and ordering agreement booleans.

    Raises:
        ValueError: If scores or K values are invalid.
    """

    if not isinstance(actual_scores, np.ndarray) or not isinstance(
        expected_scores, np.ndarray
    ):
        raise ValueError("score inputs must be NumPy arrays")

    if actual_scores.ndim != 1 or expected_scores.ndim != 1:
        raise ValueError("score inputs must be one-dimensional")

    if actual_scores.shape != expected_scores.shape:
        raise ValueError("score inputs must have identical shapes")

    if actual_scores.size == 0:
        raise ValueError("score inputs must not be empty")

    for name, array in (
        ("actual_scores", actual_scores),
        ("expected_scores", expected_scores),
    ):
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
            array.dtype, np.complexfloating
        ):
            raise ValueError(f"{name} must contain real numeric values")

    if not np.isfinite(actual_scores).all() or not np.isfinite(
        expected_scores
    ).all():
        raise ValueError("score inputs must contain only finite values")

    if not isinstance(k_values, tuple) or not k_values:
        raise ValueError("k_values must be a non-empty tuple")

    for k in k_values:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("each K value must be a positive integer")

    if len(set(k_values)) != len(k_values):
        raise ValueError("k_values must not contain duplicates")

    actual_ranking = np.lexsort(
        (np.arange(actual_scores.size), -actual_scores)
    )
    expected_ranking = np.lexsort(
        (np.arange(expected_scores.size), -expected_scores)
    )

    results: dict[int, dict[str, bool]] = {}

    for k in k_values:
        effective_k = min(k, actual_scores.size)

        actual_top_k = actual_ranking[:effective_k]
        expected_top_k = expected_ranking[:effective_k]

        results[k] = {
            "membership_agreement": bool(
                set(actual_top_k) == set(expected_top_k)
            ),
            "ordering_agreement": bool(
                np.array_equal(actual_top_k, expected_top_k)
            ),
        }

    return results
