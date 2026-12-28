"""Tests for the IDL median filters in apogee_drp.utils.numerics."""

import numpy as np
import pytest

from apogee_drp.utils import numerics


def cr_filter(values, width):
    """The ap3d cosmic-ray model: MEDFILT2D(dim=2, /edge_copy, /even)."""
    return numerics.idl_medfilt2d(values, width, edge_copy=True, even=True)


def test_medfilt2d_cr_width_one_returns_copy():
    """A width-one rolling median preserves values but returns a copy."""

    values = np.array([[1.0, np.nan, 3.0]], dtype=np.float32)
    result = cr_filter(values, 1)
    np.testing.assert_equal(result, values)
    assert result is not values

def test_medfilt2d_cr_idl_edge_copy_and_nans():
    """The rolling median ignores NaNs and copies complete-window medians."""

    values = np.array([[1.0, np.nan, 9.0, 3.0]], dtype=np.float32)
    result = cr_filter(values, 3)
    np.testing.assert_allclose(result, [[5.0, 5.0, 5.0, 5.0]])

def test_medfilt2d_cr_matches_ap3d_idl_edges():
    """Width 11 reproduces the asymmetric IDL edges for 45 differences."""

    values = np.arange(45, dtype=np.float32)[None, :]
    result = cr_filter(values, 11)

    np.testing.assert_array_equal(result[0, :6], 5.0)
    np.testing.assert_array_equal(result[0, 5:39], np.arange(5, 39))
    np.testing.assert_array_equal(result[0, 38:], 38.0)

def test_medfilt2d_cr_even_width_uses_idl_even_median():
    """An even window averages its two middle values like IDL /EVEN."""

    values = np.arange(8, dtype=np.float32)[None, :]
    result = cr_filter(values, 4)

    np.testing.assert_allclose(
        result,
        [[1.5, 1.5, 1.5, 2.5, 3.5, 4.5, 4.5, 4.5]],
    )

def test_medfilt2d_cr_rejects_oversized_width():
    """The median-filter width cannot exceed the filtering dimension."""

    with pytest.raises(ValueError, match="must not exceed"):
        cr_filter(np.ones((2, 3)), 4)

def test_medfilt2d_cr_full_width():
    """A full-width filter copies the sole complete-window median."""

    values = np.array([[1.0, 4.0, 8.0, 20.0]], dtype=np.float32)
    result = cr_filter(values, 4)
    np.testing.assert_allclose(result, [[6.0, 6.0, 6.0, 6.0]])


@pytest.mark.parametrize("numba", [True, False])
def test_medfilt2d_cr_numba_and_numpy_paths_agree(monkeypatch, numba):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(200, 45)).astype(np.float32)
    values[rng.random(values.shape) < 0.2] = np.nan
    expected = numerics.idl_medfilt2d(values.astype(np.float64), 11,
                                      edge_copy=True, even=True)
    if not numba:
        monkeypatch.setattr(numerics, "_medfilt2d_edge_even_float32", None)
    result = cr_filter(values, 11)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected.astype(np.float32))


def test_medfilt1d_and_medfilt2d_differ_only_at_the_last_filtered_pixel():
    values = np.random.default_rng(1).normal(size=2048).astype(np.float32)
    one = numerics.idl_medfilt1d(values, 7, dtype=np.float32)
    two = numerics.idl_medfilt2d(values, 7)
    np.testing.assert_array_equal(np.flatnonzero(one != two), [2044])
    assert two[2044] == values[2044]            # MEDFILT2D leaves it unfiltered


def test_medfilt1d_upper_median_versus_even():
    values = np.array([1.0, np.nan, 3.0, 5.0, 7.0])
    np.testing.assert_array_equal(numerics.idl_medfilt1d(values, 3),
                                  [1.0, 3.0, 5.0, 5.0, 7.0])
    np.testing.assert_array_equal(numerics.idl_medfilt1d(values, 3, even=True),
                                  [1.0, 2.0, 4.0, 5.0, 7.0])


def test_medfilt1d_axis():
    values = np.random.default_rng(2).normal(size=(5, 40))
    np.testing.assert_array_equal(
        numerics.idl_medfilt1d(values, 7, edge_copy=1, axis=1),
        numerics.idl_medfilt1d(values.T, 7, edge_copy=1).T)
