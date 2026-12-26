"""The per-exposure wavelength-shift functions split out of wave.skycal and
fpi.fpi1dwavecal (design M3).

What is tested:

1. skyshift recovers a known sky-line shift (a slope with row plus one
   offset per chip) from a synthetic exposure, and says so when there are
   too few lines.
2. shift_wave_pars applies a shift the way skycal did.
3. group_waves gives the wavelengths of one dither group.
4. sky_rows: a sky plan (all fibers), apo1m single-star plans, and FPS
   configurations (sky fibers of spectrograph 2 from the confSummary).

skycal and fpi1dwavecal themselves are checked against the previous code
on production exposures (ap1D identical), outside the unit tests.
"""

import os

import numpy as np
import pytest
from astropy.io import ascii, fits

from apogee_drp.apred import wave

LINES = os.path.join(os.path.dirname(__file__), "..", "data", "skylines", "airglow.txt")


def _skylines():
    """The airglow list, without lines within 8 pixels of another one
    (equal-strength blends in a synthetic spectrum bias the centres) or
    within 150 pixels of the detector edges (the 101-pixel median filter)."""
    lines = ascii.read(LINES)
    lines = lines[(lines["XPIX"] > 150) & (lines["XPIX"] < 1898)]
    keep = np.ones(len(lines), bool)
    for i in range(len(lines)):
        near = (lines["CHIPNUM"] == lines["CHIPNUM"][i]) & \
            (np.abs(lines["XPIX"] - lines["XPIX"][i]) < 8)
        keep[i] = near.sum() == 1
    return lines[keep]


def _waves(lines):
    """A smooth solution per chip that puts each line at its XPIX."""
    waves = {}
    for ichip, chip in enumerate("abc"):
        sel = lines["CHIPNUM"] == ichip + 1
        coef = np.polyfit(lines["XPIX"][sel], lines["WAVE"][sel], 2)
        row = np.polyval(coef, np.arange(2048))
        waves[chip] = np.tile(row, (300, 1))
    return waves


def _frame(lines, waves, w, rows, peak=5000.0, sigma=1.3, seed=0):
    """A synthetic ap1D: Gaussian sky lines at the solution's pixels
    shifted by w[0]*row + w[1+chip], on rows ``rows``."""
    rng = np.random.default_rng(seed)
    x = np.arange(2048)
    frame = {}
    for ichip, chip in enumerate("abc"):
        flux = 100.0 + rng.normal(0, 1.0, (300, 2048))
        sel = lines["CHIPNUM"] == ichip + 1
        for row in rows:
            shift = w[0] * row + w[ichip + 1]
            for wl in lines["WAVE"][sel]:
                pix = wave.wave2pix(wl, waves[chip][row, :]) + shift
                flux[row] += peak * np.exp(-0.5 * ((x - pix) / sigma) ** 2)
        header = fits.Header()
        header["FILENAME"] = "apRaw-12345678-001.fits"     # as ap2d writes it
        frame[chip] = fits.HDUList([
            fits.PrimaryHDU(header=header), fits.ImageHDU(flux.astype("f4")),
            fits.ImageHDU(np.ones((300, 2048), "f4")),
            fits.ImageHDU(np.zeros((300, 2048), "i2"))])
    return frame


# 1. skyshift

def test_skyshift_recovers_a_known_shift():
    lines = _skylines()
    waves = _waves(lines)
    rows = np.arange(10, 300, 12)
    truth = np.array([4.0e-4, 0.12, -0.08, 0.05])
    res = wave.skyshift(_frame(lines, waves, truth, rows), rows, waves, lines)
    assert res["ok"]
    assert res["nuse"] >= 0.9 * res["nlines"]
    # The fit is a plain least-squares mean, so a few lines that the
    # synthetic spectrum renders badly pull a chip's offset by a few
    # hundredths of a pixel: a loose check of the parameters' order, sign
    # and size.  The exact behaviour is checked against the previous code.
    assert abs(res["w"][0] - truth[0]) < 1e-4
    np.testing.assert_allclose(res["w"][1:], truth[1:], atol=0.05)


def test_skyshift_too_few_lines():
    lines = _skylines()
    waves = _waves(lines)
    rows = np.arange(10, 300, 12)
    res = wave.skyshift(_frame(lines, waves, [0, 0, 0, 0], rows, peak=0.0), rows, waves, lines)
    assert not res["ok"] and res["w"] is None


# 2. and 3.

def test_shift_wave_pars():
    allpars = np.arange(14 * 300, dtype=float).reshape(14, 300)
    w = [1e-3, 0.1, 0.2, 0.3]
    new = wave.shift_wave_pars(allpars, w, npoly=4)
    rows = np.arange(300)
    for ichip in range(3):
        np.testing.assert_allclose(new[4 + ichip], allpars[4 + ichip] - (w[0] * rows + w[ichip + 1]))
    np.testing.assert_array_equal(np.delete(new, [4, 5, 6], 0), np.delete(allpars, [4, 5, 6], 0))
    assert new is not allpars


def test_group_waves():
    pars = np.random.default_rng(1).normal(size=(30, 300))
    out = wave.group_waves(pars, 2)
    x = np.zeros([3, 2048])
    x[0] = np.arange(2048)
    x[1] = 2                   # chip b
    x[2] = 2
    np.testing.assert_array_equal(out["b"][17], wave.func_multi_poly(x, *pars[:, 17], npoly=4))


# 4. sky_rows

def test_sky_rows_sky_plan():
    rows, nosky = wave.sky_rows({"platetype": "sky", "mjd": 61370}, load=None)
    np.testing.assert_array_equal(rows, np.arange(300))
    assert not nosky


def test_sky_rows_apo1m_single():
    p = {"platetype": "single", "telescope": "apo1m", "mjd": 58000, "fixfiberid": 1,
         "APEXP": {"single": [222]}}
    rows, _ = wave.sky_rows(p, load=None)
    np.testing.assert_array_equal(rows, np.sort(300 - np.array([218, 220, 223, 226, 227, 228,
                                                                229, 230, 231])))


CONFSUMMARY = """typedef struct {
  char category[20];
  int spectrographId;
  int fiberId;
} FIBERMAP;

FIBERMAP sky_apogee 2 5
FIBERMAP science 2 6
FIBERMAP sky_boss 2 290
FIBERMAP sky_apogee 1 7
FIBERMAP sky_apogee 2 -1
"""


class _Load:
    def __init__(self, path):
        self.path = path

    def filename(self, root, configid=None, **kw):
        assert root == "confSummary"
        return self.path


def test_sky_rows_fps(tmp_path):
    f = tmp_path / "confSummary-1.par"
    f.write_text(CONFSUMMARY)
    rows, nosky = wave.sky_rows({"platetype": "normal", "plateid": 1, "mjd": 61381},
                                load=_Load(str(f)))
    np.testing.assert_array_equal(rows, [10, 295])
    assert not nosky


def test_sky_rows_fps_without_sky_fibers(tmp_path):
    f = tmp_path / "confSummary-1.par"
    f.write_text(CONFSUMMARY.replace("sky_apogee", "science").replace("sky_boss", "science"))
    rows, nosky = wave.sky_rows({"platetype": "normal", "plateid": 1, "mjd": 61381},
                                load=_Load(str(f)))
    assert len(rows) == 0 and nosky
