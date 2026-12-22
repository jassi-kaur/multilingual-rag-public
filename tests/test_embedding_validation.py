"""Tests for multilingual E5 embedding vector validation."""

import numpy as np
import pytest

from multilingual_rag.embeddings.config import E5Config
from multilingual_rag.embeddings.validation import (
    LEGACY_NORM_ATOL,
    NORM_ATOL,
    VECTOR_ATOL,
    VECTOR_RTOL,
    ranking_agreement,
    validate_embeddings,
    vectors_close,
)


@pytest.fixture
def config() -> E5Config:
    return E5Config()


def _unit_rows(row_count: int = 2) -> np.ndarray:
    embeddings = np.zeros((row_count, 384), dtype=np.float32)

    for row_index in range(row_count):
        embeddings[row_index, row_index] = 1.0

    return embeddings


def test_numerical_tolerances_are_pinned() -> None:
    assert VECTOR_RTOL == 1e-6
    assert VECTOR_ATOL == 1e-7
    assert NORM_ATOL == 5e-7
    assert LEGACY_NORM_ATOL == 1e-3


def test_accepts_valid_matrix_and_does_not_modify_input(
    config: E5Config,
) -> None:
    embeddings = _unit_rows()
    original = embeddings.copy()

    assert validate_embeddings(embeddings, config) is None
    np.testing.assert_array_equal(embeddings, original)


@pytest.mark.parametrize(
    ("embeddings", "config_value", "expected_rows"),
    [
        ([[1.0] * 384], E5Config(), None),
        (np.zeros((1, 384), dtype=np.float32), object(), None),
        (np.zeros((1, 384), dtype=np.float32), E5Config(), True),
        (np.zeros((1, 384), dtype=np.float32), E5Config(), 1.0),
        (np.zeros((1, 384), dtype=np.float32), E5Config(), "1"),
    ],
    ids=[
        "wrong-embedding-type",
        "wrong-config-type",
        "boolean-expected-rows",
        "float-expected-rows",
        "string-expected-rows",
    ],
)
def test_rejects_wrong_types_with_value_error(
    embeddings: object,
    config_value: object,
    expected_rows: object,
) -> None:
    with pytest.raises(ValueError):
        validate_embeddings(embeddings, config_value, expected_rows)


def test_rejects_float16_embeddings(config: E5Config) -> None:
    embeddings = _unit_rows().astype(np.float16)

    with pytest.raises(ValueError, match="float32"):
        validate_embeddings(embeddings, config)


def test_rejects_unnormalized_vector(config: E5Config) -> None:
    embeddings = _unit_rows(row_count=1)
    embeddings[0, 0] = 2.0

    with pytest.raises(ValueError, match=r"row 0.*L2 norm"):
        validate_embeddings(embeddings, config)


def test_bad_row_among_good_rows_reports_its_index_and_norm(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=3)
    embeddings[1, 1] = 2.0

    with pytest.raises(ValueError) as exc_info:
        validate_embeddings(embeddings, config)

    message = str(exc_info.value)
    assert "row 1" in message
    assert "2.0" in message


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_non_finite_error_reports_row_and_value(
    config: E5Config,
    invalid_value: float,
) -> None:
    embeddings = _unit_rows(row_count=3)
    embeddings[1, 7] = invalid_value

    with pytest.raises(ValueError) as exc_info:
        validate_embeddings(embeddings, config)

    message = str(exc_info.value)
    assert "row 1" in message
    assert "column 7" in message
    assert repr(np.float32(invalid_value)) in message


def test_accepts_norm_inside_new_tolerance(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=1)
    embeddings[0, 0] = np.float32(1.0 + NORM_ATOL * 0.5)

    assert validate_embeddings(embeddings, config) is None


def test_rejects_norm_outside_new_tolerance(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=1)
    embeddings[0, 0] = np.float32(1.0 + NORM_ATOL * 1.5)

    with pytest.raises(ValueError, match=r"row 0.*L2 norm"):
        validate_embeddings(embeddings, config)


def test_accepts_norm_inside_legacy_tolerance(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=1)
    embeddings[0, 0] = np.float32(
        1.0 + LEGACY_NORM_ATOL * 0.5
    )

    assert validate_embeddings(
        embeddings,
        config,
        norm_atol=LEGACY_NORM_ATOL,
    ) is None


def test_rejects_norm_outside_legacy_tolerance(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=1)
    embeddings[0, 0] = np.float32(
        1.0 + LEGACY_NORM_ATOL * 1.5
    )

    with pytest.raises(ValueError, match=r"row 0.*L2 norm"):
        validate_embeddings(
            embeddings,
            config,
            norm_atol=LEGACY_NORM_ATOL,
        )


@pytest.mark.parametrize(
    "invalid_tolerance",
    [
        -1.0,
        np.nan,
        np.inf,
        -np.inf,
        True,
        False,
        "0.000001",
        None,
    ],
    ids=[
        "negative",
        "nan",
        "positive-infinity",
        "negative-infinity",
        "boolean-true",
        "boolean-false",
        "string",
        "none",
    ],
)
def test_rejects_invalid_norm_tolerance(
    config: E5Config,
    invalid_tolerance: object,
) -> None:
    embeddings = _unit_rows(row_count=1)

    with pytest.raises(ValueError, match="norm_atol"):
        validate_embeddings(
            embeddings,
            config,
            norm_atol=invalid_tolerance,
        )


def test_accepts_matching_expected_rows(config: E5Config) -> None:
    embeddings = _unit_rows(row_count=3)

    assert validate_embeddings(
        embeddings,
        config,
        expected_rows=3,
    ) is None


def test_rejects_expected_rows_mismatch(config: E5Config) -> None:
    embeddings = _unit_rows(row_count=2)

    with pytest.raises(ValueError, match="expected_rows is 3"):
        validate_embeddings(embeddings, config, expected_rows=3)


def test_rejects_negative_expected_rows(config: E5Config) -> None:
    embeddings = _unit_rows(row_count=1)

    with pytest.raises(ValueError, match="non-negative"):
        validate_embeddings(embeddings, config, expected_rows=-1)


@pytest.mark.parametrize(
    "embeddings",
    [
        np.zeros(384, dtype=np.float32),
        np.zeros((1, 1, 384), dtype=np.float32),
        np.zeros((0, 384), dtype=np.float32),
        np.zeros((1, 383), dtype=np.float32),
        np.zeros((1, 385), dtype=np.float32),
    ],
    ids=[
        "one-dimensional",
        "three-dimensional",
        "empty-batch",
        "wrong-width-short",
        "wrong-width-long",
    ],
)
def test_rejects_invalid_shapes(
    embeddings: np.ndarray,
    config: E5Config,
) -> None:
    with pytest.raises(ValueError):
        validate_embeddings(embeddings, config)


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_rejects_non_float32_dtypes(
    dtype: type,
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=1).astype(dtype)

    with pytest.raises(ValueError, match="float32"):
        validate_embeddings(embeddings, config)


def test_rejects_zero_vector_row_with_norm_error(
    config: E5Config,
) -> None:
    embeddings = _unit_rows(row_count=2)
    embeddings[1] = 0.0

    with pytest.raises(ValueError) as exc_info:
        validate_embeddings(embeddings, config)

    message = str(exc_info.value)
    assert "row 1" in message
    assert "L2 norm" in message
    assert "0.0" in message


# ---------------------------------------------------------------------------
# Stage 3.4 D3: Synthetic comparison-helper tests
# ---------------------------------------------------------------------------


def test_vectors_close_accepts_identical_arrays() -> None:
    actual = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

    assert vectors_close(actual, actual.copy()) is True


def test_vectors_close_accepts_difference_inside_tolerance() -> None:
    actual = np.array([[0.0, 0.0]], dtype=np.float32)
    expected = np.array([[VECTOR_ATOL * 0.5, 0.0]], dtype=np.float32)

    assert vectors_close(actual, expected) is True


def test_vectors_close_rejects_difference_outside_tolerance() -> None:
    actual = np.array([[0.0, 0.0]], dtype=np.float32)
    expected = np.array([[VECTOR_ATOL * 2.0, 0.0]], dtype=np.float32)

    assert vectors_close(actual, expected) is False


def test_vectors_close_uses_custom_tolerances() -> None:
    actual = np.array([[0.0]], dtype=np.float64)
    expected = np.array([[1e-4]], dtype=np.float64)

    assert vectors_close(
        actual,
        expected,
        rtol=0.0,
        atol=1e-3,
    ) is True


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (np.zeros((2,)), np.zeros((3,))),
        (np.array(["a"]), np.array(["a"])),
        (np.array([1 + 2j]), np.array([1 + 2j])),
        (np.array([np.nan]), np.array([0.0])),
        (np.array([np.inf]), np.array([0.0])),
        (np.array([1.0], dtype=object), np.array([1.0], dtype=object)),
    ],
    ids=[
        "different-shapes",
        "string-arrays",
        "complex-arrays",
        "nan-values",
        "infinite-values",
        "object-arrays",
    ],
)
def test_vectors_close_rejects_invalid_inputs(
    actual: np.ndarray,
    expected: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        vectors_close(actual, expected)


@pytest.mark.parametrize(
    ("rtol", "atol"),
    [
        (-1.0, 0.0),
        (0.0, -1.0),
        (np.nan, 0.0),
        (0.0, np.inf),
        (True, 0.0),
        (0.0, "0.1"),
    ],
)
def test_vectors_close_rejects_invalid_tolerances(
    rtol: object,
    atol: object,
) -> None:
    actual = np.array([1.0])

    with pytest.raises(ValueError):
        vectors_close(actual, actual.copy(), rtol=rtol, atol=atol)


def test_ranking_agreement_accepts_identical_rankings() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6])

    results = ranking_agreement(scores, scores.copy())

    assert set(results) == {1, 3, 5, 10}

    for result in results.values():
        assert result["membership_agreement"] is True
        assert result["ordering_agreement"] is True


def test_ranking_agreement_detects_different_membership() -> None:
    actual = np.array([0.9, 0.8, 0.7, 0.6])
    expected = np.array([0.9, 0.8, 0.65, 0.7])

    results = ranking_agreement(
        actual,
        expected,
        k_values=(1, 2, 3, 4),
    )

    assert results[1]["membership_agreement"] is True
    assert results[2]["membership_agreement"] is True
    assert results[3]["membership_agreement"] is False
    assert results[4]["membership_agreement"] is True


def test_ranking_agreement_separates_membership_from_ordering() -> None:
    actual = np.array([0.9, 0.8, 0.7])
    expected = np.array([0.9, 0.7, 0.8])

    results = ranking_agreement(
        actual,
        expected,
        k_values=(3,),
    )

    assert results[3]["membership_agreement"] is True
    assert results[3]["ordering_agreement"] is False


def test_ranking_agreement_breaks_exact_ties_by_row_index() -> None:
    actual = np.array([0.5, 0.5, 0.4])
    expected = np.array([0.5, 0.5, 0.4])

    results = ranking_agreement(
        actual,
        expected,
        k_values=(1, 2, 3),
    )

    assert all(
        result["membership_agreement"]
        and result["ordering_agreement"]
        for result in results.values()
    )


def test_ranking_agreement_caps_k_at_available_rows() -> None:
    actual = np.array([0.9, 0.8])
    expected = np.array([0.9, 0.8])

    results = ranking_agreement(
        actual,
        expected,
        k_values=(1, 3, 5, 10),
    )

    assert set(results) == {1, 3, 5, 10}

    for result in results.values():
        assert result["membership_agreement"] is True
        assert result["ordering_agreement"] is True


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (np.array([[0.9, 0.8]]), np.array([[0.9, 0.8]])),
        (np.array([0.9, 0.8]), np.array([0.9])),
        (np.array([], dtype=np.float64), np.array([], dtype=np.float64)),
        (np.array(["a", "b"]), np.array(["a", "b"])),
        (np.array([1 + 2j]), np.array([1 + 2j])),
        (np.array([np.nan]), np.array([0.9])),
        (np.array([np.inf]), np.array([0.9])),
        (
            np.array([1.0], dtype=object),
            np.array([1.0], dtype=object),
        ),
    ],
    ids=[
        "two-dimensional",
        "different-lengths",
        "empty-scores",
        "string-scores",
        "complex-scores",
        "nan-scores",
        "infinite-scores",
        "object-scores",
    ],
)
def test_ranking_agreement_rejects_invalid_scores(
    actual: np.ndarray,
    expected: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        ranking_agreement(actual, expected)


@pytest.mark.parametrize(
    "k_values",
    [
        (),
        (1, 1),
        (0,),
        (-1,),
        (1.5,),
        (True,),
        (None,),
    ],
    ids=[
        "empty",
        "duplicates",
        "zero",
        "negative",
        "float",
        "boolean",
        "none",
    ],
)
def test_ranking_agreement_rejects_invalid_k_values(
    k_values: tuple,
) -> None:
    scores = np.array([0.9, 0.8])

    with pytest.raises(ValueError):
        ranking_agreement(scores, scores.copy(), k_values=k_values)
