"""Tests for calibration-index and shared numerical helpers."""

import numpy as np
import pytest

from apogee_drp.apred.cal.index import readcalstr
from apogee_drp.utils.numerics import robust_slope


def _records(rows):
    return np.array(
        rows, dtype=[("mjd1", "i4"), ("mjd2", "i4"), ("name", "U20")]
    )


def test_readcalstr_empty_returns_zero():
    assert readcalstr(None, 60000) == 0
    assert readcalstr(_records([]), 60000) == 0


def test_readcalstr_inclusive_date_boundaries():
    records = _records([(59000, 60000, "123")])
    assert readcalstr(records, 59000) == 123
    assert readcalstr(records, 60000) == 123
    assert readcalstr(records, 60001) == 0


def test_readcalstr_last_overlap_wins(capsys):
    records = _records([(59000, 60000, "1"), (59500, 60500, "2")])
    assert readcalstr(records, 59700) == 2
    assert "will use last" in capsys.readouterr().out


def test_readcalstr_silent_overlap(capsys):
    records = _records([(59000, 60000, "1"), (59500, 60500, "2")])
    assert readcalstr(records, 59700, verbose=False) == 2
    assert capsys.readouterr().out == ""


def test_readcalstr_preserves_non_numeric_names():
    records = _records([(59000, 60000, "daily-60000")])
    assert readcalstr(records, 59500) == "daily-60000"


def test_readcalstr_rejects_missing_fields():
    records = np.array([(1,)], dtype=[("mjd1", "i4")])
    with pytest.raises(ValueError, match="mjd1, mjd2, and name"):
        readcalstr(records, 1)


def test_robust_slope_exact_line():
    x = np.arange(100.0)
    assert np.isclose(robust_slope(x, 4.2 * x - 19), 4.2)


def test_robust_slope_handles_unsorted_multidimensional_input():
    x = np.array([[4, 1, 3], [0, 5, 2]], dtype=float)
    y = -2 * x + 7
    assert np.isclose(robust_slope(x, y), -2)


def test_robust_slope_ignores_nonfinite_pairs():
    x = np.arange(10.0)
    y = 3 * x
    x[2], y[7] = np.nan, np.inf
    assert np.isclose(robust_slope(x, y), 3)


def test_robust_slope_resists_large_outlier():
    x = np.arange(100.0)
    y = 1.5 * x + 4
    y[[25, 50, 75]] += [1e6, -1e6, 1e6]
    # Preserve the exact IDL quartile estimator rather than silently replacing
    # it with a different robust regression algorithm.
    assert np.isclose(robust_slope(x, y), 1.5, rtol=0.01)


def test_robust_slope_rejects_different_lengths():
    with pytest.raises(ValueError, match="same number"):
        robust_slope(np.arange(5), np.arange(6))


def test_robust_slope_rejects_too_few_points():
    with pytest.raises(ValueError, match="four"):
        robust_slope([1, 2, 3], [2, 4, 6])


