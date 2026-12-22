"""Telluric fit options beyond IDL APTELLURIC.

- ``choose_models_by_chi2``: the frame's model (scale) of each species by
  the standards' joint, error-weighted chi-square.  The IDL first pass
  scores each species alone, with the other species' lines left in, and
  picks the wrong models when the species' lines overlap.
- ``form="power"``: the strength scales the optical depth.
- ``clip``: residual outliers (unflagged bad pixels) are dropped from the
  star fit.
"""

import numpy as np
import pytest

from apogee_drp.apred.visit.telluric import (
    choose_models_by_chi2,
    fit_telluric_star,
    select_telluric_models,
    telluric_transmission,
)

NPIX = 3 * 700
SCALES = (0.5, 1.0, 1.5, 2.0)


def _optical_depths(seed=3):
    """Line optical depths of three species whose lines overlap."""
    rng = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    tau = np.zeros((NPIX, 3))
    for species, (nline, depth) in enumerate(((60, 0.6), (60, 0.8), (70, 1.2))):
        centres = rng.uniform(20, NPIX - 20, nline)
        depths = depth * rng.uniform(0.2, 1.0, nline)
        for centre, d in zip(centres, depths):
            tau[:, species] += d * np.exp(-0.5 * ((x - centre) / 1.3) ** 2)
    return tau


def _models(tau):
    """Model grid (npix, 3, 4): exp(-scale * tau) for the four scales."""
    return np.exp(-tau[:, :, None] * np.asarray(SCALES)[None, None, :])


def _star(transmission, snr=300.0, seed=5):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, NPIX)
    flux = 5000.0 * (1 + 0.2 * x - 0.1 * x**2) * transmission
    error = flux / snr
    return flux + rng.normal(0, 1, NPIX) * error, error


def test_power_form_scales_optical_depth():
    models = np.array([[0.9, 0.8, 0.25]])
    np.testing.assert_allclose(
        telluric_transmission(models, [1.0, 1.0, 0.5], form="power"), [0.36]
    )
    with pytest.raises(ValueError):
        telluric_transmission(models, [1.0, 1.0, 1.0], form="cubic")


def test_power_form_fits_saturated_lines():
    tau = _optical_depths()
    flux, error = _star(np.prod(np.exp(-1.4 * tau), axis=1))
    models = np.exp(-tau)
    power = fit_telluric_star(flux, error, models, form="power")
    linear = fit_telluric_star(flux, error, models, form="linear")
    np.testing.assert_allclose(power.scale, 1.4, atol=0.02)
    assert power.rchisq < 1.5
    assert linear.rchisq > 2 * power.rchisq


def test_clip_drops_outlier_pixels():
    tau = _optical_depths()
    models = np.exp(-tau)
    flux, error = _star(np.prod(models, axis=1), snr=60.0)
    rng = np.random.default_rng(11)
    bad = rng.choice(np.where(np.prod(models, axis=1) < 0.95)[0], 25, replace=False)
    flux[bad] *= 0.4
    raw = fit_telluric_star(flux, error, models)
    clipped = fit_telluric_star(flux, error, models, clip=5.0)
    assert raw.rchisq > 3
    assert clipped.rchisq < 1.5
    np.testing.assert_allclose(clipped.scale, 1.0, atol=0.03)


@pytest.mark.parametrize("true_index", [(1, 1, 0), (2, 0, 3)])
def test_chi2_choice_recovers_models_when_lines_overlap(true_index):
    tau = _optical_depths()
    grid = _models(tau)
    transmission = np.prod(
        np.exp(-tau * np.asarray([SCALES[i] for i in true_index])[None, :]), axis=1
    )
    nstar = 5
    stars = []
    for star in range(nstar):
        flux, error = _star(transmission, seed=20 + star)
        stars.append((star, flux, error, None, None))
    models = np.repeat(grid[None], nstar, axis=0)
    start = select_telluric_models(stars[0][1], grid)
    best, fits, scores = choose_models_by_chi2(stars, models, start)
    np.testing.assert_array_equal(best, true_index)
    assert len(fits) == nstar and all(fit.status > 0 for fit in fits)
    assert scores[tuple(true_index)] == min(scores.values())
