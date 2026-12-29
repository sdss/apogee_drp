"""Tests for the merged PSF calibration file (apred/psffile.py)."""

import os

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import psf, psffile, traceextract
from apogee_drp.apred.cal import psfcal, psfwidth

NX = 2048


def _profiles(ntrace=5, seed=3):
    """Profiles of different heights (as curved traces have), with a few NaNs."""
    rng = np.random.default_rng(seed)
    coef = np.zeros((ntrace, 3))
    coef[:, 0] = 30.0 + 15.0 * np.arange(ntrace)
    coef[:, 1] = 1e-3 * np.arange(ntrace)
    coef[:, 2] = -1e-6
    epsf = []
    for i in range(ntrace):
        lo = int(coef[i, 0]) - 6
        h = 12 + i                      # heights 12..16: the cube is zero padded
        img = rng.random((h, NX)).astype(np.float32)
        img[0, 5 + i] = np.nan
        epsf.append({"fiber": 10 * i + 3, "lo": lo, "hi": lo + h - 1, "img": img})
    return epsf, coef


@pytest.mark.parametrize("compress", [True, False])
def test_round_trip_is_exact(tmp_path, compress):
    epsf, coef = _profiles()
    tset = psfwidth.trace_traceset(coef)
    wset = {"func": "legendre", "xmin": 0.0, "xmax": 2047.0, "coeff": np.ones((5, 5)),
            "proftype": 3, "medwidth": [1.1, 1.2, 1.3, 1.4]}
    head = fits.Header(); head["AVGDIST"] = 0.25
    out = tmp_path / "apPSF-a-00000001.fits"
    psffile.write_psf_file(out, epsf=epsf, coef=coef, fwhm=np.full(5, 2.5),
                           gaussy=coef[:, 0], fluxcoef=np.ones((5, 5)), traceset=tset,
                           widthset=wset, header=head, compress=compress)
    assert psffile.is_merged(out)
    p = psffile.read_psf_file(out)
    assert p.header["AVGDIST"] == 0.25 and p.header["NTRACES"] == 5
    back = p.epsf()
    for a, b in zip(epsf, back):
        assert (a["fiber"], a["lo"], a["hi"]) == (b["fiber"], b["lo"], b["hi"])
        np.testing.assert_array_equal(a["img"], b["img"])     # NaNs too (lossless)
    x = np.arange(NX)
    for c, b in zip(coef, back):
        np.testing.assert_array_equal(b["cent"], np.polynomial.polynomial.polyval(x, c).astype(np.float32))
    np.testing.assert_array_equal(p.traceset["coeff"], tset["coeff"])
    assert p.widthset["proftype"] == 3
    np.testing.assert_allclose(p.widthset["medwidth"], [1.1, 1.2, 1.3, 1.4])


def test_compressed_file_is_smaller(tmp_path):
    epsf, coef = _profiles()
    for p_ in epsf:                     # smooth profiles compress well
        p_["img"] = np.round(p_["img"] * 64) / 64
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    psffile.write_psf_file(a, epsf=epsf, coef=coef, compress=True)
    psffile.write_psf_file(b, epsf=epsf, coef=coef, compress=False)
    assert a.stat().st_size < b.stat().st_size


def test_old_readers_accept_the_merged_file(tmp_path):
    epsf, coef = _profiles()
    out = tmp_path / "apPSF-b-00000002.fits"
    psffile.write_psf_file(out, epsf=epsf, coef=coef, fwhm=np.full(5, 2.4),
                           traceset=psfwidth.trace_traceset(coef))
    # loadepsf: as for an apEPSF file
    loaded = psf.loadepsf(out)
    assert [p_["fiber"] for p_ in loaded] == [p_["fiber"] for p_ in epsf]
    np.testing.assert_array_equal(loaded[2]["img"], epsf[2]["img"])
    # read_psf_calibration: TRACE table, summed image, TRACESET
    cal = traceextract.read_psf_calibration(str(out))
    np.testing.assert_allclose(cal["trace"]["coef"], coef)
    np.testing.assert_allclose(cal["trace"]["fwhm"], 2.4)
    expect = np.zeros((2048, NX), np.float32)
    for p_ in epsf:
        expect[p_["lo"]:p_["hi"] + 1] += np.nan_to_num(p_["img"])
    np.testing.assert_allclose(cal["image"], expect)
    np.testing.assert_allclose(traceextract.traceset2xy(cal["traceset"]),
                               np.stack([np.polynomial.polynomial.polyval(np.arange(NX), c)
                                         for c in coef], 1), atol=1e-3)


def test_old_epsf_is_not_merged(tmp_path):
    epsf, _ = _profiles()
    old = tmp_path / "apEPSF-a-00000003.fits"
    psf.saveepsf(old, epsf, compress=False)
    assert not psffile.is_merged(old)
    assert len(psf.loadepsf(old)) == len(epsf)


def test_merge_python_built_pair(tmp_path):
    """merge_psf_files: the apPSF coef and the apEPSF profiles, with the TRACESET
    recomputed (old Python apPSF files store unscaled coefficients)."""
    epsf, coef = _profiles()
    nfib = len(epsf)
    epsf_file = tmp_path / "apEPSF-c-00000004.fits"
    x = np.arange(NX)
    for p_, c in zip(epsf, coef):
        p_["cent"] = np.polynomial.polynomial.polyval(x, c)
    psf.saveepsf(epsf_file, epsf, compress=False)
    # An old-style Python apPSF: TRACE table, image, TRACESET = coef.T, WIDTHSET = ones
    table = np.zeros(nfib, dtype=[("fiber", "i2"), ("coef", "f8", (3,)), ("fwhm", "f4"),
                                  ("fluxcoef", "f8", (5,)), ("gaussy", "f4")])
    table["fiber"] = [p_["fiber"] for p_ in epsf]
    table["coef"] = coef
    table["fwhm"] = 2.355
    psf_file = tmp_path / "apPSF-c-00000004.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(table, name="TRACE"),
                  fits.ImageHDU(np.zeros((8, 8), np.float32), name="PSF"),
                  fits.ImageHDU(coef.T, name="TRACESET"),
                  fits.ImageHDU(np.ones_like(coef.T), name="WIDTHSET")]).writeto(psf_file)
    out = tmp_path / "merged.fits"
    psffile.merge_psf_files(psf_file, epsf_file, out)
    p = psffile.read_psf_file(out)
    assert p.widthset is None
    assert p.traceset["func"] == "poly"
    np.testing.assert_allclose(traceextract.traceset2xy(p.traceset).T,
                               [p_["cent"] for p_ in epsf], atol=1e-3)
    for a, b in zip(epsf, p.epsf()):
        np.testing.assert_array_equal(a["img"].astype(np.float32), b["img"])
        np.testing.assert_array_equal(a["cent"].astype(np.float32), b["cent"])


# ---------------------------------------------------------------------------
# Part 2: the switch, the product definition and the readers' lookups
# ---------------------------------------------------------------------------

class _Load:
    """Minimal ApLoad: apPSF/apEPSF/apETrace names in one directory."""
    prefix = "ap"

    def __init__(self, directory):
        self.dir = directory

    def filename(self, root, num=None, mjd=None, chip=None):
        def one(c):
            return str(self.dir / ("ap%s-%s-%08d.fits" % (root, c, int(num))))
        if isinstance(chip, (list, tuple)):
            return {c: one(c) for c in chip}
        return one(chip)


def _write_merged(load, num, chips="abc"):
    epsf, coef = _profiles()
    for c in chips:
        psffile.write_psf_file(load.filename("PSF", num=num, chip=c), epsf=epsf, coef=coef)
    return epsf, coef


@pytest.mark.parametrize("value,expect", [("", False), ("0", False), ("no", False),
                                          ("1", True), ("true", True), ("ON", True)])
def test_switch(monkeypatch, value, expect):
    monkeypatch.setenv(psffile.SWITCH, value)
    assert psffile.merged_enabled() is expect


def test_psf_product_files(tmp_path, monkeypatch):
    from apogee_drp.datamodel import products
    load = _Load(tmp_path)
    monkeypatch.delenv(psffile.SWITCH, raising=False)
    # Switch off, nothing built: the three-file set, in the old order
    files = products.product_files(load, "psf", 1234, mjd=0)
    assert [os.path.basename(f)[:8] for f in files] == ["apPSF-a-", "apPSF-b-", "apPSF-c-",
        "apEPSF-a", "apEPSF-b", "apEPSF-c", "apETrace"[:8], "apETrace"[:8], "apETrace"[:8]]
    # Switch on: only the apPSF files
    monkeypatch.setenv(psffile.SWITCH, "1")
    assert len(products.product_files(load, "psf", 1234, mjd=0)) == 3
    assert not products.product_exists(load, "psf", 1234, mjd=0)
    # Switch off, merged files on disk: the product is the three apPSF files, complete
    monkeypatch.delenv(psffile.SWITCH)
    _write_merged(load, 1234)
    assert len(products.product_files(load, "psf", 1234, mjd=0)) == 3
    assert products.product_exists(load, "psf", 1234, mjd=0)


def test_lookups_prefer_a_merged_apPSF(tmp_path):
    load = _Load(tmp_path)
    # Old layout (and nothing at all): the apEPSF / apETrace names
    assert psffile.epsf_filename(load, 5, "a").endswith("apEPSF-a-00000005.fits")
    assert psffile.trace_filename(load, 5, "a").endswith("apETrace-a-00000005.fits")
    fits.PrimaryHDU(np.zeros((2, 2))).writeto(load.filename("PSF", num=5, chip="a"))
    assert psffile.epsf_filename(load, 5, "a").endswith("apEPSF-a-00000005.fits")
    # Merged apPSF: it, even with a left-over apEPSF next to it
    _write_merged(load, 6, chips="b")
    open(load.filename("EPSF", num=6, chip="b"), "w").close()
    assert psffile.epsf_filename(load, 6, "b").endswith("apPSF-b-00000006.fits")
    assert psffile.trace_filename(load, 6, "b").endswith("apPSF-b-00000006.fits")
    # An empty apPSF is not merged
    open(load.filename("PSF", num=7, chip="c"), "w").close()
    assert not psffile.is_merged(load.filename("PSF", num=7, chip="c"))


def test_load_trace_and_open_epsf_match_the_old_files(tmp_path):
    """The traces and the apEPSF HDUs read from a merged file equal the
    apETrace (polyval of coef, float32) and apEPSF the builder writes."""
    epsf, coef = _profiles()
    x = np.arange(NX)
    for p_, c in zip(epsf, coef):
        p_["cent"] = np.polynomial.polynomial.polyval(x, c).astype(np.float32)
    merged = tmp_path / "apPSF-a-00000008.fits"
    psffile.write_psf_file(merged, epsf=epsf, coef=coef)
    old_epsf = tmp_path / "apEPSF-a-00000008.fits"
    psf.saveepsf(old_epsf, epsf, compress=False)
    old_trace = tmp_path / "apETrace-a-00000008.fits"
    fits.PrimaryHDU(np.array([p_["cent"] for p_ in epsf], np.float32)).writeto(old_trace)
    np.testing.assert_array_equal(psffile.load_trace(merged), psffile.load_trace(old_trace))
    with psffile.open_epsf(old_epsf) as a, psffile.open_epsf(merged) as b:
        assert len(a) == len(b)
        fa, fb = psf.mkfiber2hdu(a), psf.mkfiber2hdu(b)
        assert fa == fb
        for i in range(1, len(a)):
            for col in ("FIBER", "LO", "HI", "CENT"):
                np.testing.assert_array_equal(a[i].data[col], b[i].data[col])
            np.testing.assert_array_equal(np.nan_to_num(a[i].data["IMG"][0]),
                                          np.nan_to_num(b[i].data["IMG"][0]))
        # The profile samples the model-PSF grid is made from
        fibs = sorted(fa)
        np.testing.assert_array_equal(psf.getprofdata(fibs, [100, 300], a, fa),
                                      psf.getprofdata(fibs, [100, 300], b, fb))
