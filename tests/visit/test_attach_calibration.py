"""attach_calibration (M9): the ap1D's own wavelengths, no silent fallback."""
from types import SimpleNamespace

import numpy as np
import pytest

from apogee_drp.apred.visit import read


def _setup(monkeypatch, wave=True):
    nfib, npix = 3, 4
    monkeypatch.setattr(read, "_lsf_coefficients", lambda key: np.ones((nfib, 2)))
    monkeypatch.setattr(read, "_wave_solution",
                        lambda key: (np.full((nfib, 2), 7.0), np.full((nfib, npix), 7.0)))
    monkeypatch.setattr(read, "_file_key", lambda f: (f,))
    chips = [SimpleNamespace(flux=np.zeros((nfib, npix)),
                             wcoef=np.full((nfib, 2), 1.0) if wave else None,
                             wavelength=np.full((nfib, npix), 1.0) if wave else None,
                             sky=None, skyerr=None, telluric=None, telluricerr=None)
             for _ in range(3)]
    visit = SimpleNamespace(wave_files=["w"] * 3, lsf_files=["l"] * 3, plate_dir="/p")
    return chips, visit


def test_own_wavelengths_kept(monkeypatch):
    chips, visit = _setup(monkeypatch)
    read.attach_calibration(chips, visit)
    assert all((c.wavelength == 1.0).all() and c.lsfcoef is not None for c in chips)


def test_newwave_replaces(monkeypatch):
    chips, visit = _setup(monkeypatch)
    read.attach_calibration(chips, visit, newwave=True)
    assert all((c.wavelength == 7.0).all() and (c.wcoef == 7.0).all() for c in chips)


def test_missing_wavelengths_are_an_error(monkeypatch):
    chips, visit = _setup(monkeypatch, wave=False)
    with pytest.raises(ValueError, match="no wavelengths"):
        read.attach_calibration(chips, visit)
