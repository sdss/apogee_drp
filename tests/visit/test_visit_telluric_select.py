"""Model (scale) selection of the telluric standard fits, as IDL APTELLURIC.

The apTelluric grids hold four models per species (scales 0.5, 1, 1.5, 2
of the optical depth).  IDL picks one per species in its first pass
(APTELLURIC_SPECFIT, specfitopt=2: the strength minimizing the scatter of
the corrected spectrum, for each model) and the Python port must pick the
same one.  The earlier port minimized the median |residual| against a
rough continuum instead, and chose differently on real frames (e.g.
[3, 0, 1] where IDL chose [1, 1, 0]).
"""

import numpy as np
import pytest

from apogee_drp.apred.visit.telluric import (
    _check_telluric_correction,
    fit_telluric_star,
    select_telluric_models,
)

NPIX = 3 * 700
SCALES = (0.5, 1.0, 1.5, 2.0)


def _optical_depths(seed=3):
    """Line optical depths of three species, each in its own third of the
    spectrum (IDL scores each species with the others' lines left in, so
    they must not overlap for the true model to be the best one)."""
    rng = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    tau = np.zeros((NPIX, 3))
    third = NPIX // 3
    for species, (nline, depth) in enumerate(((25, 0.6), (25, 0.8), (30, 1.2))):
        centres = rng.uniform(species * third + 20, (species + 1) * third - 20, nline)
        depths = depth * rng.uniform(0.2, 1.0, nline)
        for centre, d in zip(centres, depths):
            tau[:, species] += d * np.exp(-0.5 * ((x - centre) / 1.3) ** 2)
    return tau


def _models(tau):
    """Model grid (npix, 3, 4): exp(-scale * tau) for the four scales."""
    return np.exp(-tau[:, :, None] * np.asarray(SCALES)[None, None, :])


def _star(tau, true_index, snr=300.0, seed=5):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, NPIX)
    continuum = 5000.0 * (1 + 0.2 * x - 0.1 * x ** 2)
    transmission = np.prod(
        np.exp(-tau * np.asarray([SCALES[i] for i in true_index])[None, :]), axis=1
    )
    flux = continuum * transmission
    error = flux / snr
    return flux + rng.normal(0, 1, NPIX) * error, error


def test_check_telluric_correction_recovers_strength():
    tau = _optical_depths()[:, 1]
    model = np.exp(-tau)
    for strength in (0.6, 1.0, 1.7):
        spectrum = 1 + strength * (model - 1)
        lines = model < 0.99
        scale, std = _check_telluric_correction(spectrum[lines], model[lines])
        assert scale == pytest.approx(strength, abs=0.02)
        assert std < 1e-3


@pytest.mark.parametrize("true_index", [(1, 1, 0), (0, 2, 3), (3, 0, 1)])
def test_selects_true_model_per_species(true_index):
    tau = _optical_depths()
    flux, _ = _star(tau, true_index)
    best = select_telluric_models(flux, _models(tau))
    np.testing.assert_array_equal(best, true_index)


def test_fit_telluric_star_uses_selected_models():
    tau = _optical_depths()
    true_index = (1, 1, 0)
    flux, error = _star(tau, true_index)
    fit = fit_telluric_star(flux, error, _models(tau))
    assert fit.status == 1
    np.testing.assert_array_equal(fit.best_model, true_index)
    np.testing.assert_allclose(fit.scale, 1.0, atol=0.03)


def test_no_lines_returns_none():
    flux = np.full(NPIX, 1000.0)
    models = np.ones((NPIX, 3, 4))
    assert select_telluric_models(flux, models) is None
