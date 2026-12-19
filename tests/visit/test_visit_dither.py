"""Tests for :func:`apogee_drp.apred.visit.dither.dither_history`."""

import numpy as np
from astropy.io import fits
from astropy.table import Table

from apogee_drp.apred.visit.dither import dither_history


def _plate(path, jd, shifts):
    """Write a minimal apPlate-a file: spectra, plugmap tables, SHIFT, then
    PAIR with the RELSHIFT column (HDU 14, as ap1dvisit writes it)."""
    primary = fits.PrimaryHDU()
    primary.header["JD-MID"] = jd
    names = ["FLUX", "ERROR", "MASK", "WAVELENGTH", "SKY FLUX", "SKY ERROR",
             "TELLURIC", "TELLURIC ERROR", "WAVE COEFFICIENTS", "LSF COEFFICIENTS"]
    hdus = [primary] + [fits.ImageHDU(np.zeros((2, 4)), name=n) for n in names]
    for name, table in [("PLUGMAP", dict(FIBERID=[1])), ("PLUGMAP HEADER", dict(PLATE=[1])),
                        ("SHIFT", dict(FRAMENUM=[1], SHIFT=[9.0])),
                        ("PAIR", dict(FRAMENUM=np.arange(len(shifts)),
                                      RELSHIFT=np.asarray(shifts, float)))]:
        hdus.append(fits.table_to_hdu(Table(table)))
        hdus[-1].header["EXTNAME"] = name
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(path)


def test_dither_history_collects_shifts_and_writes_them(tmp_path, monkeypatch):
    _plate(tmp_path / "f" / "1" / "59000" / "apPlate-a-1-59000.fits", 100.0, [0.0, 0.5])
    _plate(tmp_path / "f" / "2" / "59001" / "apPlate-a-2-59001.fits", 101.0, [0.25])
    (tmp_path / "f" / "3" / "59002").mkdir(parents=True)
    (tmp_path / "f" / "3" / "59002" / "apPlate-a-3-59002.fits").write_text("bad")
    monkeypatch.chdir(tmp_path)
    jd, shift = dither_history(plot=False, verbose=False)
    order = np.argsort(jd, kind="stable")
    assert list(jd[order]) == [100.0, 100.0, 101.0]
    assert sorted(shift) == [0.0, 0.25, 0.5]
    saved = np.loadtxt(tmp_path / "dither.dat")
    assert saved.shape == (3, 2)
