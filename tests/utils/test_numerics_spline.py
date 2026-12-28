"""apogee_drp.utils.numerics.spline: IDL SPLINE (Cline tension spline)."""

import numpy as np
from scipy.interpolate import CubicSpline

from apogee_drp.utils import numerics


def _data():
    x = np.linspace(0.1, 10.0, 100)
    return x, np.sin(x) + 0.1 * x


def test_passes_through_knots():
    x, y = _data()
    np.testing.assert_allclose(numerics.spline(x, y, x), y, atol=1e-12)


def test_default_tension_close_to_cubic():
    x, y = _data()
    t = np.linspace(0.1, 10.0, 1000)
    np.testing.assert_allclose(numerics.spline(x, y, t), CubicSpline(x, y)(t), atol=2e-4)


def test_tension_reproduces_line_exactly():
    x = np.array([0.0, 1.0, 2.5, 3.0, 5.0])
    t = np.linspace(0.0, 5.0, 37)
    np.testing.assert_allclose(numerics.spline(x, 2 * x - 1, t), 2 * t - 1, atol=1e-10)


def test_more_tension_moves_toward_linear():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    t = np.linspace(0.0, 4.0, 81)
    linear = np.interp(t, x, y)
    loose = np.abs(numerics.spline(x, y, t, sigma=0.01) - linear).max()
    tight = np.abs(numerics.spline(x, y, t, sigma=10.0) - linear).max()
    assert tight < loose
