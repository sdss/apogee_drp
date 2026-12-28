"""The 2d and calib1d steps as functions (design M4): ap2d.extract and
calib1d.run.

What is tested:

1. calib1d.flux_calibrate gives exactly what ap2dproc's flux division gave
   when it starts from the same values, and within 1e-6 relative when it
   starts from the float32 ap1X instead of the float64 extraction.
2. calib1d.fpi_flux, the FPI-lit test, on lit and unlit fibers.
3. calib1d.run on a synthetic ap1X:
   - no apFlux: no ap1D in strict mode (rule 1); an uncalibrated ap1D in
     the shim's mode;
   - sky shift: the wavelengths are the base solution shifted by the fit,
     the HISTORY and WAVEFILE cards are skycal's, FLUXCAL is HDU 7 and
     FPITABLE (HDU 6) is empty; the FLUX/ERROR/MASK headers come from the
     ap1X;
   - a failed sky fit: unshifted wavelengths and WSHIFTOK = F (rule 2);
   - FPI shift: each chip gets its own FPITABLE and fpi1dwavecal's cards;
   - the FPI - sky check (FPISKY): the sky fit on the same frame, compared
     with the FPI wavelengths, which stay in the ap1D;
   - a second run gives the same file (from the base calibration only).
4. ap2d.extract: a missing input is reported, not built; an up-to-date
   ap1X is skipped; a new extraction key re-extracts and deletes the
   ap1D (rule 3).
5. ap2dproc refuses to flux-calibrate or add wavelengths to an ap1X.

The shim (ap2d.ap2d on a plan file) is checked against the previous code
on production exposures, outside the unit tests.
"""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from apogee_drp import datamodel as dm
from apogee_drp.apred import ap2d, calib1d, wave, fpi
from apogee_drp.apred.ap2d import BADERR, errout

CHIPS = "abc"
NUM = 58190020


@pytest.fixture
def load(tmp_load):
    """ApLoad with every file under the test's tmp_path (conftest)."""
    calib1d._WAVESOL.clear()
    calib1d._FPIWAVE.clear()
    return tmp_load


def _old_flux_division(flux, err, mask, fluxcal):
    """ap2dproc's flux division and write, on its [npix, nfiber] arrays."""
    f = np.array(flux, np.float64).T.copy()
    e = np.array(err, np.float64).T.copy()
    m = np.array(mask).T.copy()
    f /= fluxcal.T
    bderr = (e == BADERR)
    e /= fluxcal.T
    e[bderr] = BADERR
    bd = ~np.isfinite(f)
    f[bd] = 0.
    e[bd] = BADERR
    m[bd] = 1
    e = errout(e)
    return f.astype(np.float32).T, e.astype(np.float32).T, m.astype(np.int16).T


def _cards(header):
    """The cards of an extension header that the writer doesn't make itself."""
    skip = ("XTENSION", "BITPIX", "PCOUNT", "GCOUNT", "EXTEND", "SIMPLE")
    return [(c.keyword, c.value, c.comment) for c in header.cards
            if c.keyword not in skip and not c.keyword.startswith(("NAXIS", "Z"))
            and c.keyword not in ("CHECKSUM", "DATASUM")]


def _extraction(shape=(300, 2048), seed=1):
    rng = np.random.default_rng(seed)
    flux = rng.normal(1000, 300, shape)
    err = np.abs(rng.normal(30, 5, shape))
    err[0, :10] = BADERR
    err[1, :5] = -1.0
    mask = np.zeros(shape, np.int16)
    mask[2, :3] = 1
    fluxcal = rng.uniform(0.5, 1.5, shape).astype(np.float32)
    fluxcal[3, :4] = 0.0          # gives non-finite flux
    fluxcal[4, 5] = np.nan
    return flux, err, mask, fluxcal


# 1. Flux division

def test_flux_calibrate_matches_ap2dproc():
    flux, err, mask, fluxcal = _extraction((20, 64))
    err = errout(err)
    # From the same (float32) values: identical
    f32, e32 = flux.astype(np.float32), err.astype(np.float32)
    new = calib1d.flux_calibrate(f32, e32, mask, fluxcal)
    old = _old_flux_division(f32, e32, mask, fluxcal)
    for a, b in zip(new, old):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    # From the float32 ap1X instead of the float64 extraction: 1e-6
    old64 = _old_flux_division(flux, err, mask, fluxcal)
    np.testing.assert_array_equal(new[2], old64[2])
    for a, b in zip(new[:2], old64[:2]):
        good = (b != 0) & np.isfinite(b)
        assert np.max(np.abs(a[good] / b[good] - 1)) < 1e-6
    # The bad pixels
    assert new[2][3, 0] == 1 and new[0][3, 0] == 0 and new[1][3, 0] == BADERR
    assert new[1][0, 0] == BADERR and new[1][1, 0] == BADERR


# 2. The FPI-lit test

def test_fpi_flux_lit_and_unlit():
    flux = np.zeros((300, 2048), np.float32)
    flux[[75, 225], :] = 65.0 * 30
    assert calib1d.fpi_flux(flux, 30) == pytest.approx(65.0)
    assert calib1d.fpi_flux(flux, 30) >= calib1d.FPI_MINFLUX
    assert calib1d.fpi_flux(flux, 30, telescope="lco25m") < calib1d.FPI_MINFLUX
    flux[[75, 225], :] = 5.0 * 30
    assert calib1d.fpi_flux(flux, 30) < calib1d.FPI_MINFLUX


# 3. calib1d.run

def _write_ap1x(load, seed=1):
    flux, err, mask, fluxcal = _extraction(seed=seed)
    err = errout(err)
    chips = []
    for ichip, ch in enumerate(CHIPS):
        head = fits.Header()
        head["CHIP"] = ch
        head["NREAD"] = 30
        head["FILENAME"] = "/data/apogee/raw/61381/apRaw-%08d-001.fits" % NUM
        head["HISTORY"] = "AP2D: extracted"
        chips.append(dm.ChipFrame(flux=(flux * (ichip + 1)).astype(np.float32),
                                  err=err.astype(np.float32), mask=mask, header=head))
    files = calib1d.ap1x_files(NUM, load)
    for chip, f in zip(chips, files):
        ap2d.write_atomic(chip, "1X", f)
    return files, fluxcal


def _write_flux(load, fluxid, fluxcal):
    files, _ = calib1d.flux_files(fluxid, load)
    os.makedirs(os.path.dirname(files[0]), exist_ok=True)
    for f in files:
        fits.PrimaryHDU(fluxcal).writeto(f)
    return files


def _wavesol(tmp_path):
    allpars = np.zeros((7, 300))
    allpars[0, :] = 16000.0             # zero point (npoly=4)
    allpars[1, :] = 1.0                 # dispersion-like
    return (None, 4, allpars, {}, str(tmp_path) + "/t/")


def test_run_without_apflux(load):
    _write_ap1x(load)
    res = calib1d.run(NUM, load, {"mjd": 61381, "fluxid": 0, "waveid": 61381})
    assert res["status"] == "missing_calibration" and res["files"] == []
    assert not any(os.path.exists(f) for f in calib1d.ap1d_files(NUM, load))
    # The shim's mode: an uncalibrated ap1D, as today's cal and extra plans
    res = calib1d.run(NUM, load, {"mjd": 61381}, strict=False)
    assert res["status"] == "success"
    x = dm.read_files("1X", calib1d.ap1x_files(NUM, load))
    d = dm.read_files("1D", res["files"])
    for ch in CHIPS:
        np.testing.assert_array_equal(d.chip(ch).flux, x.chip(ch).flux)
        assert d.chip(ch).wavelength is None
        assert d.chip(ch).extra.get("fluxcal") is None
        assert d.chip(ch).header["RAWFILE"] == "ap1X-%s-%08d.fits.fz" % (ch, NUM)


def _sky_run(load, tmp_path, monkeypatch, result):
    xfiles, fluxcal = _write_ap1x(load)
    _write_flux(load, 58190015, fluxcal)
    monkeypatch.setattr(calib1d, "wave_solution", lambda waveid, load: _wavesol(tmp_path))
    seen = {}

    def fake_skyshift(frame, skyrows, waves, skylines, **kw):
        seen["flux"] = frame["b"][1].data
        seen["skyrows"] = skyrows
        return result

    monkeypatch.setattr(wave, "skyshift", fake_skyshift)
    monkeypatch.setattr(calib1d, "skylines", lambda: None)
    recipe = {"mjd": 61381, "fluxid": 58190015, "waveid": 61381, "shift_method": "sky"}
    res = calib1d.run(NUM, load, recipe, skyrows=np.arange(10))
    return res, xfiles, fluxcal, seen


def test_run_sky_shift(load, tmp_path, monkeypatch):
    w = np.array([1e-4, 0.1, 0.2, 0.3])
    res, xfiles, fluxcal, seen = _sky_run(
        load, tmp_path, monkeypatch, {"ok": True, "w": w, "linestr": "L", "use": "U"})
    assert res["status"] == "success" and res["shift_used"] == "sky" and res["shift_ok"]
    assert res["linestr"] == "L"
    np.testing.assert_array_equal(seen["skyrows"], np.arange(10))
    allpars = _wavesol(tmp_path)[2]
    expect = wave.save_apWave(wave.shift_wave_pars(allpars, w, npoly=4), npoly=4)
    x = dm.read_files("1X", xfiles)
    for ichip, (ch, f) in enumerate(zip(CHIPS, res["files"])):
        with fits.open(f) as hdul, fits.open(xfiles[ichip]) as xh:
            assert [h.name for h in hdul] == ["PRIMARY", "FLUX", "ERROR", "MASK",
                                              "WAVELENGTH", "WAVEPARS", "FPITABLE",
                                              "FLUXCAL"]
            # The shift fit saw the flux-calibrated spectra, as written
            if ch == "b":
                np.testing.assert_array_equal(seen["flux"], hdul[1].data)
            np.testing.assert_array_equal(hdul[4].data, expect[ichip][2].data)
            np.testing.assert_array_equal(hdul[5].data, expect[ichip][1].data)
            np.testing.assert_array_equal(hdul[7].data, fluxcal)
            assert hdul[6].data is None or len(hdul[6].data) == 0
            new = calib1d.flux_calibrate(x.chip(ch).flux, x.chip(ch).err,
                                         x.chip(ch).mask, fluxcal)
            np.testing.assert_array_equal(hdul[1].data, new[0])
            # Extension headers from the ap1X
            for i in (1, 2, 3):
                assert _cards(hdul[i].header) == _cards(xh[i].header)
            h = hdul[0].header
            hist = " ".join(h["HISTORY"])
            ffile = calib1d.flux_files(58190015, load)[0][ichip]
            assert ("AP2D: extracted AP2D: Flux Calibrating the spectra with: AP2D: "
                    + ffile[:60]) in hist
            assert list(h["HISTORY"])[-2] == "Added wavelengths from SKYCAL, waveid: 00061381"
            assert list(h["HISTORY"])[-1].startswith("Wavelength shift parameters  1.00000e-04")
            assert h["CHIP"] == ch
            assert h["WAVEFILE"].endswith("apWave-%s-61381.fits" % ch)
            assert h["WSHIFT"] == "sky" and h["WSHIFTOK"] is True
            assert h["RAWFILE"] == os.path.basename(xfiles[ichip])
            assert h["FLUXFILE"].endswith("/58190015")


def test_run_failed_sky_fit_is_unshifted(load, tmp_path, monkeypatch):
    res, xfiles, fluxcal, seen = _sky_run(
        load, tmp_path, monkeypatch, {"ok": False, "w": None, "linestr": None, "use": None})
    assert res["status"] == "success" and not res["shift_ok"]
    np.testing.assert_array_equal(res["w"], np.zeros(4))
    allpars = _wavesol(tmp_path)[2]
    expect = wave.save_apWave(allpars, npoly=4)
    with fits.open(res["files"][0]) as hdul:
        np.testing.assert_array_equal(hdul[4].data, expect[0][2].data)
        assert hdul[0].header["WSHIFTOK"] is False


def _fpi_result():
    rng = np.random.default_rng(3)
    lines = [Table({"chip": np.full(4, ch), "row": np.arange(4) + i, "x": rng.uniform(0, 2048, 4)})
             for i, ch in enumerate(CHIPS)]
    return {"waves": rng.uniform(15000, 17000, (3, 300, 2048)),
            "chippars": rng.normal(size=(3, 14, 300)),
            "lincoefs": [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])],
            "linestr": lines, "method": "y", "lincoef": None, "coef": None,
            "mlinestr": None}


def test_run_fpi_shift(load, tmp_path, monkeypatch):
    xfiles, fluxcal = _write_ap1x(load)
    _write_flux(load, 58190015, fluxcal)
    fres = _fpi_result()
    monkeypatch.setattr(calib1d, "fpi_solution",
                        lambda fpiid, load: {"file": "/cal/apWaveFPI-61381-58190010.fits"})
    monkeypatch.setattr(fpi, "fpishift", lambda frame, fpiwave, **kw: fres)
    recipe = {"mjd": 61381, "fluxid": 58190015, "fpiid": 58190010, "shift_method": "fpi"}
    res = calib1d.run(NUM, load, recipe)
    assert res["shift_used"] == "fpi" and res["fpiflux"] is not None
    for ichip, f in enumerate(res["files"]):
        with fits.open(f) as hdul:
            np.testing.assert_array_equal(hdul[4].data, fres["waves"][ichip])
            np.testing.assert_array_equal(hdul[5].data, fres["chippars"][ichip])
            assert hdul[5].name == "WAVEPARS"
            # Each chip its own lines
            np.testing.assert_array_equal(hdul[6].data["row"], fres["linestr"][ichip]["row"])
            h = hdul[0].header
            assert h["FPIPAR0"] == fres["lincoefs"][ichip][0] and h["FPINPARS"] == 2
            assert h["FPIFILE"] == h["WAVEFILE"] == "/cal/apWaveFPI-61381-58190010.fits"
            assert list(h["HISTORY"])[-1] == "Added wavelengths from FPI cal, fpiid: 58190010"
            assert h["WSHIFT"] == "fpi" and "FPIFLUX" in h


def test_run_fpi_shift_checks_against_sky(load, tmp_path, monkeypatch):
    # FPI wavelengths = the base solution offset by +0.05 km/s; the sky
    #   fit finds no shift, so FPI - sky = 0.05 km/s.  The ap1D keeps the
    #   FPI wavelengths.
    xfiles, fluxcal = _write_ap1x(load)
    _write_flux(load, 58190015, fluxcal)
    monkeypatch.setattr(calib1d, "wave_solution", lambda waveid, load: _wavesol(tmp_path))
    base = wave.save_apWave(_wavesol(tmp_path)[2], npoly=4)
    fres = _fpi_result()
    fres["waves"] = np.array([base[i][2].data * (1 + 0.05 / calib1d.CLIGHT) for i in range(3)])
    monkeypatch.setattr(calib1d, "fpi_solution",
                        lambda fpiid, load: {"file": "/cal/apWaveFPI-61381-58190010.fits"})
    monkeypatch.setattr(fpi, "fpishift", lambda frame, fpiwave, **kw: fres)
    calls = []

    def fake_skyshift(frame, skyrows, waves, skylines, **kw):
        calls.append(skyrows)
        return {"ok": True, "w": np.zeros(4), "linestr": None, "use": None}

    monkeypatch.setattr(wave, "skyshift", fake_skyshift)
    monkeypatch.setattr(calib1d, "skylines", lambda: None)
    recipe = {"mjd": 61381, "fluxid": 58190015, "waveid": 61381, "fpiid": 58190010,
              "shift_method": "fpi"}
    res = calib1d.run(NUM, load, recipe, skyrows=np.arange(10))
    assert len(calls) == 1 and res["shift_used"] == "fpi"
    assert res["fpisky"] == pytest.approx(0.05, abs=1e-6)
    # (chip a of the toy solution has no positive wavelengths: no value)
    vals = [v for v in res["fpisky_chips"] if v is not None]
    assert len(vals) == 2 and all(v == pytest.approx(0.05, abs=1e-6) for v in vals)
    for ichip, f in enumerate(res["files"]):
        with fits.open(f) as hdul:
            np.testing.assert_array_equal(hdul[4].data, fres["waves"][ichip].astype(hdul[4].data.dtype))
            h = hdul[0].header
            assert h["FPISKY"] == pytest.approx(0.05, abs=1e-5)
            assert h["FPISKYB"] == pytest.approx(0.05, abs=1e-5) and "FPISKYA" not in h
    # Without the check, or a failed sky fit: no FPISKY
    res = calib1d.run(NUM, load, recipe, skyrows=np.arange(10), fpicheck=False)
    assert res["fpisky"] is None and len(calls) == 1
    assert "FPISKY" not in fits.getheader(res["files"][0])
    monkeypatch.setattr(wave, "skyshift", lambda *a, **k: {"ok": False, "w": None})
    res = calib1d.run(NUM, load, recipe, skyrows=np.arange(10))
    assert res["fpisky"] is None and res["shift_used"] == "fpi"


def test_wave_difference():
    w = np.full((3, 64), 16000.0)
    assert calib1d.wave_difference(w * (1 + 1 / calib1d.CLIGHT), w) == pytest.approx(1.0)
    bad = w.copy(); bad[:] = np.nan
    assert calib1d.wave_difference(bad, w) is None


def test_run_twice_gives_the_same_file(load, tmp_path, monkeypatch):
    w = np.array([1e-4, 0.1, 0.2, 0.3])
    res1, *_ = _sky_run(load, tmp_path, monkeypatch, {"ok": True, "w": w, "linestr": None, "use": None})
    first = [fits.getdata(f, 1) for f in res1["files"]], [fits.getdata(f, 4) for f in res1["files"]]
    recipe = {"mjd": 61381, "fluxid": 58190015, "waveid": 61381, "shift_method": "sky"}
    res2 = calib1d.run(NUM, load, recipe, skyrows=np.arange(10))
    for f, a, b in zip(res2["files"], *first):
        np.testing.assert_array_equal(fits.getdata(f, 1), a)
        np.testing.assert_array_equal(fits.getdata(f, 4), b)


# 4. ap2d.extract

def _extract_inputs(load, psfid):
    for f in load.filename("2D", num=NUM, chip=list(CHIPS)).values():
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w").close()
    for f in load.filename("PSF", num=psfid, chip=list(CHIPS)).values():
        os.makedirs(os.path.dirname(f), exist_ok=True)
        fits.HDUList([fits.PrimaryHDU(),
                      fits.BinTableHDU(Table({"fiber": np.arange(300)}))]).writeto(f)


def test_extract(load, monkeypatch):
    calls = []

    def fake_ap2dproc(inpfile, psffile, exttype, load=None, outdir=None, outtype="1D",
                      header_cards=None, **kw):
        calls.append((inpfile, psffile, exttype, outtype, kw.get("fluxcalfile")))
        for ch in CHIPS:
            head = fits.Header()
            for k, v in header_cards.items():
                head[k] = v
            chip = dm.ChipFrame(flux=np.ones((3, 4), "f4"), err=np.ones((3, 4), "f4"),
                                mask=np.zeros((3, 4), "i2"), header=head)
            ap2d.write_atomic(chip, "1X", os.path.join(
                outdir, "ap1X-%s-%08d.fits.fz" % (ch, int(os.path.basename(inpfile)))))
        return [], []

    monkeypatch.setattr(ap2d, "ap2dproc", fake_ap2dproc)
    recipe = {"psfid": 58190013, "modelpsf": None, "exttype": 4}

    # A missing input is reported, nothing is built
    res = ap2d.extract(NUM, load, recipe)
    assert res["status"] == "missing_input" and "ap2D-a-58190020" in res["reason"]
    assert calls == []

    _extract_inputs(load, 58190013)
    ap1d = calib1d.ap1d_files(NUM, load)
    for f in ap1d:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w").close()
    res = ap2d.extract(NUM, load, recipe)
    assert res["status"] == "success" and len(calls) == 1
    assert calls[0][1].endswith("/%08d" % 58190013) and calls[0][2:] == (4, "1X", None)
    assert all(os.path.exists(f) for f in res["files"])
    assert not any(os.path.exists(f) for f in ap1d)          # rule 3
    assert fits.getheader(res["files"][0])["R2DXKEY"] == res["key"]

    # Up to date: skipped
    assert ap2d.extract(NUM, load, recipe)["status"] == "skipped" and len(calls) == 1
    # clobber, or another PSF: extracted again
    assert ap2d.extract(NUM, load, recipe, clobber=True)["status"] == "success"
    _extract_inputs(load, 58190014)
    res2 = ap2d.extract(NUM, load, dict(recipe, psfid=58190014))
    assert res2["status"] == "success" and res2["key"] != res["key"] and len(calls) == 3


def test_extraction_and_calibration_keys():
    assert ap2d.extraction_key(1, None, 4) == ap2d.extraction_key(1, 0, 4)
    assert ap2d.extraction_key(1, "a-1", 5) != ap2d.extraction_key(1, "a-2", 5)
    assert calib1d.calibration_key(1, 2, 0, "sky") != calib1d.calibration_key(1, 2, 0, "none")
    assert calib1d.calibration_key(1, "2", None, "sky") == calib1d.calibration_key(1, 2, 0, "sky")


# 5. ap2dproc and ap1X

def test_ap2dproc_1x_takes_no_calibration():
    with pytest.raises(ValueError):
        ap2d.ap2dproc("/x/00000001", "/x/00000002", 4, apred="t", telescope="apo25m",
                      outtype="1X", fluxcalfile="/x/00000003")
    with pytest.raises(ValueError):
        ap2d.ap2dproc("/x/00000001", "/x/00000002", 4, apred="t", telescope="apo25m",
                      outtype="2X")


def test_plate_sky_rows_take_the_plugmap_name_from_the_raw_header(load, tmp_path, monkeypatch):
    # Plate-era recipes carry no plugid: recipe_sky_rows reads NAME from
    #   the raw chip-a header (as mkplan does) for wave.sky_rows.
    num = 27440010
    filename = load.filename
    # raw files are not under the test's tmp_path in ApLoad: put them there
    monkeypatch.setattr(load, 'filename', lambda product, **kw: str(tmp_path / 'raw' / ('apR-%s-%d.apz' % (kw['chip'], kw['num'])))
                        if product == 'R' else filename(product, **kw))
    rawfile = load.filename('R', num=num, chip='a')
    os.makedirs(os.path.dirname(rawfile), exist_ok=True)
    hdr = fits.Header()
    hdr['NAME'] = '11463-58770-01'
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2), np.float32), header=hdr)]).writeto(rawfile)
    seen = {}

    def fake_sky_rows(p, load, fps=False, inst=None):
        seen.update(p, fps=fps)
        return np.array([1, 2]), False
    monkeypatch.setattr(calib1d.wave, 'sky_rows', fake_sky_rows)
    recipe = {'num': num, 'mjd': 58770, 'plate': 11463, 'plan': 'visit',
              'skyfibers': 'plugmap', 'plugmap': 'plPlugMap'}
    rows, nosky = calib1d.recipe_sky_rows(recipe, load)
    assert list(rows) == [1, 2] and not nosky
    assert seen['plugmap'] == '11463-58770-01' and seen['plateid'] == 11463 and seen['fps'] is False
    # a plugid in the recipe wins over the header
    calib1d.recipe_sky_rows(dict(recipe, plugid='11463-58771-02'), load)
    assert seen['plugmap'] == '11463-58771-02'
    # no raw file: a clear error, not an IndexError in wave.sky_rows
    with pytest.raises(FileNotFoundError):
        calib1d.recipe_sky_rows(dict(recipe, num=27440011), load)
