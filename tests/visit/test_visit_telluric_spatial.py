"""Outlier rejection of the plate-wide telluric scale fits (``fit_spatial_scales``).

With few telluric stars the scatter about the median of the residuals can be
far smaller than the residuals, and every star is then called an outlier.
That used to drop the whole exposure (LCO 57980020 of MJD 61360).
"""

import numpy as np
import pytest

from apogee_drp.apred.visit.telluric import fit_spatial_scales
from apogee_drp.utils import numerics

# The six telluric stars of LCO exposure 57980020: positions and CH4, CO2, H2O scales
ZETA = np.array([0.124258, 0.594196, -0.146957, -0.725272, -0.288983, -0.343603])
ETA = np.array([0.233461, 0.235017, 0.133164, -0.030674, -0.116041, -0.35311])
SCALES = np.array([
    [1.333047, 1.012885, 1.584869],
    [1.381839, 1.06834, 1.580587],
    [1.361684, 1.069959, 1.634707],
    [1.348288, 1.058355, 1.718726],
    [1.325912, 1.02788, 1.598217],
    [1.382597, 1.062909, 1.610252],
])


def _surface(fit, zeta, eta):
    """Value of a linear (3-term) scale surface at each star."""
    return fit.coefficients @ np.array([np.ones(zeta.size), zeta, eta])


def test_few_consistent_stars_keep_the_exposure():
    """Six stars that agree to 3% are fit, though all fail the median-based test."""
    design = np.stack([np.ones(6), ZETA, ETA], axis=1)
    residual = SCALES[:, 0] - design @ np.linalg.lstsq(design, SCALES[:, 0], rcond=None)[0]
    assert np.all(np.abs(residual) > 2.5 * numerics.mad(residual))   # the case tested

    fits = fit_spatial_scales(ZETA, ETA, SCALES)
    assert [fit.npoints for fit in fits] == [6, 6, 6]
    for species, fit in enumerate(fits):
        assert np.abs(_surface(fit, ZETA, ETA) / SCALES[:, species] - 1).max() < 0.06


def test_normal_rejection_is_unchanged():
    """Bad stars among many are still removed with the scatter about the median."""
    rng = np.random.default_rng(1)
    zeta, eta = rng.uniform(-1, 1, (2, 14))
    scales = 1 + 0.1 * zeta[:, None] + rng.normal(0, 0.01, (14, 3))
    scales[4] += 0.5
    fits = fit_spatial_scales(zeta, eta, scales)
    linear = [np.ones(14), zeta, eta]
    for species, fit in enumerate(fits):
        # CH4 and CO2 are linear; H2O is quadratic with 10 or more stars
        terms = linear + ([zeta**2, zeta * eta, eta**2] if species == 2 else [])
        design, values = np.stack(terms, axis=1), scales[:, species]
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        keep = np.abs(residual) <= 2.5 * numerics.mad(residual)
        assert not keep[4] and keep.sum() >= 7    # the median-based test passes here
        expected = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        np.testing.assert_allclose(np.sort(fit.coefficients), np.sort(expected), rtol=1e-8)


def test_too_few_stars_still_fail():
    """Three stars cannot pass: at least four must be left for a surface."""
    with pytest.raises(ValueError, match="Not enough good"):
        fit_spatial_scales(ZETA[:3], ETA[:3], SCALES[:3])
