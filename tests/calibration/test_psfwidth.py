"""Tests for the apPSF trace widths and trace sets (apred/cal/psfwidth.py)."""

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import traceextract
from apogee_drp.apred.cal import psfcal, psfwidth
from apogee_drp.apred.cal.psfcal import TraceSolution

NX = 2048


def _frame(ny=120, ntrace=8, sigma=1.1, spacing=12.0, height=1000.0, seed=1):
    """Synthetic flat: Gaussian traces with a slight quadratic curvature."""
    rng = np.random.default_rng(seed)
    x = np.arange(NX, dtype=float)
    coef = np.zeros((ntrace, 3))
    coef[:, 0] = 20.0 + spacing * np.arange(ntrace)
    coef[:, 1] = 2e-3
    coef[:, 2] = -1e-6
    trace = coef[:, :1] + coef[:, 1:2] * x + coef[:, 2:3] * x ** 2
    rows = np.arange(ny, dtype=float)[:, None]
    flux = np.zeros((ny, NX))
    for t in trace:
        flux += height * np.exp(-0.5 * ((rows - t[None, :]) / sigma) ** 2)
    flux += rng.normal(0, 1.0, flux.shape)
    err = np.sqrt(np.maximum(flux, 1.0))
    frame = {"flux": flux.astype(np.float32), "err": err.astype(np.float32),
             "mask": np.zeros((ny, NX), np.int16), "header": fits.Header()}
    return frame, coef, trace


def test_trace_traceset_reproduces_the_pixel_polynomial():
    coef = np.array([[100.0, 0.01, -3e-6], [400.0, -0.02, 5e-6]])
    tset = psfwidth.trace_traceset(coef, nx=NX)
    assert tset["func"] == "poly" and tset["xmin"] == 0.0 and tset["xmax"] == NX - 1
    xsol = traceextract.traceset2xy(tset)          # (nx, ntrace), float32
    x = np.arange(NX)
    expect = np.stack([np.polynomial.polynomial.polyval(x, c) for c in coef], axis=1)
    assert xsol.shape == (NX, 2)
    np.testing.assert_allclose(xsol, expect, atol=1e-3)


def test_trace_fwhm_measures_the_gaussian_width_and_centre():
    frame, _, trace = _frame(sigma=1.1)
    fwhm, gaussy = psfwidth.trace_fwhm(frame["flux"], trace)
    assert np.all(np.isfinite(fwhm))
    np.testing.assert_allclose(fwhm, 2.35482 * 1.1, rtol=0.03)
    # The median over the 51 middle columns sits at the centre column's row
    np.testing.assert_allclose(gaussy, trace[:, NX // 2], atol=0.1)


def test_xy2traceset_fits_legendre_and_drops_far_outliers():
    x = np.arange(NX, dtype=float)
    truth = 1.2 + 0.1 * ((x - 1023.5) / 1023.5) ** 2
    y = np.stack([truth, truth + 0.05], axis=1)
    y[500, 0] = 40.0             # far outlier: |y - fit| > median + 4 sigma
    tset, keep = psfwidth.xy2traceset(y, ncoeff=5)
    assert tset["func"] == "legendre" and tset["coeff"].shape == (2, 5)
    assert not keep[500, 0] and keep[:, 1].all()
    fit = traceextract.traceset2xy(tset)
    np.testing.assert_allclose(fit[:, 0], truth, atol=1e-4)
    np.testing.assert_allclose(fit[:, 1], truth + 0.05, atol=1e-4)


def test_fit_flat_width_from_the_width_term():
    ntrace = 6
    flux = np.full((NX, ntrace), 100.0)
    flux[:4] = 0.0
    flux[2040:] = 0.0                    # reference columns: not fit, width 0 as IDL
    ivar = np.where(flux > 0, 1.0, 0.0)
    ansimage = np.zeros((2 * ntrace + 3, NX))
    ansimage[np.arange(ntrace) * 2 + 1] = 30.0       # width = 1 + 30/100 = 1.3
    widthset, medwidth = psfwidth.fit_flat_width(flux, ivar, ansimage, ncoeff=5, sigma=1.0)
    width = traceextract.traceset2xy(widthset)
    assert widthset["coeff"].shape == (ntrace, 5)
    # IDL fits the zeros at the 12 reference columns too, which pulls the
    # legendre fit down by up to ~2% (kept, as IDL)
    np.testing.assert_allclose(width[200:1848], 1.3, atol=0.03)
    np.testing.assert_allclose(medwidth, 1.3, atol=0.03)


def test_fit_flat_width_fills_a_fiber_with_bad_widths():
    ntrace = 4
    flux = np.full((NX, ntrace), 100.0)
    ivar = np.ones_like(flux)
    ansimage = np.zeros((2 * ntrace, NX))
    ansimage[np.arange(ntrace) * 2 + 1] = 20.0
    ansimage[2 * 2 + 1, 300:900] = -150.0       # fiber 2: width < 0 over 600 columns
    widthset, _ = psfwidth.fit_flat_width(flux, ivar, ansimage)
    width = traceextract.traceset2xy(widthset)
    assert np.all(width[:, 2] > 0)
    np.testing.assert_allclose(width[100:1948, 2], 1.2, atol=0.02)


def test_idl_width_patches():
    coeff = np.arange(300 * 5, dtype=float).reshape(300, 5)
    w = psfwidth.idl_width_patches({"coeff": coeff.copy()}, 1260012, 56821, 2)
    np.testing.assert_array_equal(w["coeff"][90], coeff[89])
    np.testing.assert_array_equal(w["coeff"][238], coeff[237])
    w = psfwidth.idl_width_patches({"coeff": coeff[:299].copy()}, 930001, 55648, 0)
    np.testing.assert_array_equal(w["coeff"][298], coeff[297])
    w = psfwidth.idl_width_patches({"coeff": coeff.copy()}, 41530011, 59715, 2)
    np.testing.assert_array_equal(w["coeff"], coeff)


def test_fix_bad_row_only_on_chip_c():
    flux = np.arange(2048 * 4, dtype=float).reshape(2048, 4) ** 1.5
    frame = {"flux": flux, "header": fits.Header()}
    assert psfcal._fix_bad_row(frame, 1) is frame
    fixed = psfcal._fix_bad_row(frame, 2)
    np.testing.assert_allclose(fixed["flux"][1842], 0.5 * (flux[1841] + flux[1843]))
    np.testing.assert_array_equal(np.delete(fixed["flux"], 1842, 0), np.delete(flux, 1842, 0))
    assert frame["flux"] is flux        # the input is not changed


def test_write_psf_has_real_widths(tmp_path):
    """_write_psf: FWHM/GAUSSY from the Gaussian fit, the scaled TRACESET and a
    proftype-3 WIDTHSET, read back by traceextract.read_psf_calibration."""
    sigma = 1.1
    frame, coef, trace = _frame(sigma=sigma)
    sol = TraceSolution(fibers=np.arange(len(coef)), trace=trace, coefficients=coef,
                        peak_positions=trace[:, NX // 2], mean_distance=0.0)
    profiles = []
    for t in trace:
        lo = int(np.floor(t.min())) - 4
        hi = int(np.ceil(t.max())) + 4
        profiles.append({"lo": lo, "hi": hi, "img": np.zeros((hi - lo + 1, NX), np.float32)})
    out = tmp_path / "apPSF-b-12345678.fits"
    psfcal._write_psf(out, frame, sol, profiles, frameid=12345678, chip_index=1)
    cal = traceextract.read_psf_calibration(str(out))
    np.testing.assert_allclose(cal["trace"]["fwhm"], 2.35482 * sigma, rtol=0.03)
    assert cal["traceset"]["func"] == "poly"
    np.testing.assert_allclose(traceextract.traceset2xy(cal["traceset"]), trace.T, atol=1e-3)
    assert cal["widthset"]["func"] == "legendre" and cal["widthset"]["proftype"] == 3
    width = traceextract.traceset2xy(cal["widthset"])
    assert width.shape == (NX, len(coef))
    # proftype 3 (exp(-|x/w|^3/3)) width of a Gaussian of sigma 1.1: about 1.3-1.6
    assert 1.0 < np.median(width[200:1848]) < 2.0
    with fits.open(out) as h:
        head = h["WIDTHSET"].header
        assert all("MEDWID%d" % i in head for i in range(1, 5))
        assert head["MEDWIDTH"] == head["MEDWID4"]
        assert h["TRACESET"].header["FUNC"] == "poly"


def test_write_psf_merged_matches_apPSF(tmp_path):
    """_write_psf(merged=True): the TRACE table, TRACESET, WIDTHSET and summed
    image read back from the merged file equal those of the apPSF."""
    frame, coef, trace = _frame()
    sol = TraceSolution(fibers=np.arange(len(coef)), trace=trace, coefficients=coef,
                        peak_positions=trace[:, NX // 2], mean_distance=12.0)
    rng = np.random.default_rng(5)
    profiles = []
    for i, t in enumerate(trace):
        lo = int(np.floor(t.min())) - 4
        hi = int(np.ceil(t.max())) + 4
        profiles.append({"fiber": i, "lo": lo, "hi": hi, "cent": t,
                         "img": rng.random((hi - lo + 1, NX)).astype(np.float32)})
    old = tmp_path / "apPSF-b-12345678.fits"
    new = tmp_path / "merged" / "apPSF-b-12345678.fits"
    new.parent.mkdir()
    psfcal._write_psf(old, frame, sol, profiles, frameid=12345678, chip_index=1)
    psfcal._write_psf(new, frame, sol, profiles, frameid=12345678, chip_index=1, merged=True)
    a = traceextract.read_psf_calibration(str(old))
    b = traceextract.read_psf_calibration(str(new))
    for col in ("fiber", "coef", "fwhm", "gaussy", "fluxcoef"):
        np.testing.assert_array_equal(np.asarray(a["trace"][col]), np.asarray(b["trace"][col]))
    for key in ("traceset", "widthset"):
        np.testing.assert_array_equal(a[key]["coeff"], b[key]["coeff"])
        assert a[key]["func"] == b[key]["func"]
    assert a["widthset"]["proftype"] == b["widthset"]["proftype"] == 3
    ny = a["image"].shape[0]
    np.testing.assert_array_equal(a["image"], b["image"][:ny])
    with fits.open(new) as h:
        assert h[0].header["AVGDIST"] == 12.0
        assert h["WIDTHSET"].header["MEDWIDTH"] == h["WIDTHSET"].header["MEDWID4"]
