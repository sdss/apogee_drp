"""load_preconvolved_telluric: reads only the airmass models it needs."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp import datamodel as dm
from apogee_drp.apred.visit.telluric import load_preconvolved_telluric

NFIB, NGRID, NPIX = 2, 40, 10


def _frame(altitude):
    wave = np.tile(np.linspace(15100.0, 15200.0, NPIX), (NFIB, 1))
    chip = SimpleNamespace(flux=np.ones((NFIB, NPIX)), wavelength=wave,
                           header=fits.Header({"ALT": altitude}))
    return [chip, chip, chip]


def _grids(tmp_path, values, air0=1.0, dair=0.5):
    files = []
    for c in "abc":
        grid = dm.layouts.LAYOUTS["Telluric"].container()
        grid.wavelength = np.tile(np.linspace(15000.0, 15300.0, NGRID), (NFIB, 1))
        grid.models = [np.full((1, 3, NFIB, NGRID), v) for v in values]
        grid.header = fits.Header({"AIR0": air0, "DAIR": dair})
        files += dm.write_files(grid, "Telluric", tmp_path / f"apTelluric-{c}.fits")
    return files


def test_single_airmass_model(tmp_path):
    result = load_preconvolved_telluric(_grids(tmp_path, [0.7]), _frame(60.0))
    assert result.shape == (NFIB, 3 * NPIX, 3, 1)
    np.testing.assert_allclose(result, 0.7)


def test_interpolates_between_bracketing_airmasses(tmp_path):
    # Altitude 30 deg is airmass 2.0: between models 2 (1.8) and 3 (2.2).
    values = [0.1, 0.2, 0.4, 0.8, 0.9]
    files = _grids(tmp_path, values, air0=1.0, dair=0.4)
    result = load_preconvolved_telluric(files, _frame(30.0))
    airmass = 1.0 / np.cos(np.deg2rad(60.0))
    weight = (airmass - 1.8) / 0.4
    np.testing.assert_allclose(result, 0.4 + weight * (0.8 - 0.4))


def test_beyond_last_airmass_uses_last_model(tmp_path):
    files = _grids(tmp_path, [0.3, 0.6], air0=1.0, dair=0.1)
    np.testing.assert_allclose(load_preconvolved_telluric(files, _frame(20.0)), 0.6)
