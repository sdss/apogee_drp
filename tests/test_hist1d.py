"""Tests of the quick per-fiber extraction of the history step (apHist1D).

apogee_drp.apred.cal.hist1d: aperture weights, trace-shift measurement,
boxcar fluxes, saturation handling from the raw .apz parts, and the whole
build_hist1d step with its apHist1D file.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import hist1d

NY = NX = 2048
SPACING = 6.7


def _traces(ntrace=300, y0=20.0, tilt=1.5):
    """Trace rows (ntrace, NX): evenly spaced, with a gentle tilt and curve."""
    x = (np.arange(NX) - 1023.5) / 1024
    return y0 + SPACING * np.arange(ntrace)[:, None] + tilt * x[None, :] + 0.8 * x[None, :] ** 2


def _image(trace, flux, sigma=1.0):
    """Count-rate image of Gaussian traces; ``flux`` per column per trace."""
    img = np.zeros((NY, NX))
    cols = np.arange(NX)
    for t, f in zip(trace, flux):
        # only the rows within 8 sigma of the trace (the rest is < 1e-14)
        lo = max(int(np.floor(t.min() - 8 * sigma)), 0)
        hi = min(int(np.ceil(t.max() + 8 * sigma)) + 1, NY)
        if hi <= lo:
            continue
        yy = np.arange(lo, hi)[:, None]
        img[lo:hi, cols] += f * np.exp(-0.5 * ((yy - t[None, :]) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    return img


def test_aperture_weights_sum_to_window():
    """Every column of an interior trace gets exactly 2 x halfwidth rows."""
    tr = _traces(5, y0=100.3)
    rows, w = hist1d.aperture(tr, 3.25)
    np.testing.assert_allclose(w.sum(1), 6.5, atol=1e-5)
    # the window is centered on the trace (to the pixel sampling)
    cen = (w * rows).sum(1) / w.sum(1)
    np.testing.assert_allclose(cen, tr, atol=0.03)


def test_aperture_edge_rows_get_no_weight():
    tr = np.full((1, NX), 1.0)  # window runs off the bottom of the chip
    rows, w = hist1d.aperture(tr, 3.25)
    assert np.all(rows >= 0)
    np.testing.assert_allclose(w.sum(1), 1.0 + 0.5 + 3.25, atol=1e-5)


def test_quick_extract_recovers_fluxes():
    """Boxcar sums give each trace's flux to 1% despite neighbors up to 10x brighter."""
    rng = np.random.default_rng(1)
    tr = _traces()
    flux = rng.uniform(100, 1000, len(tr))
    out = hist1d.quick_extract(_image(tr, flux), tr)
    expect = flux * (hist1d.X1 - hist1d.X0)
    np.testing.assert_allclose(out["flux"], expect, rtol=1e-2)
    np.testing.assert_array_equal(out["fluxsat"], out["flux"])
    assert np.all(out["nsat"] == 0) and np.all(out["nbad"] == 0)


def test_quick_extract_counts_bad_pixels_and_returns_spectra():
    tr = _traces()
    img = _image(tr, np.full(len(tr), 100.0))
    k = 150
    r = int(round(tr[k, 1000]))
    img[r, 1000:1010] = np.nan
    out = hist1d.quick_extract(img, tr, spectrum=True)
    assert out["nbad"][k] == 10 and out["nbad"].sum() == 10
    assert out["spec"].shape == (300, NX)
    np.testing.assert_allclose(out["spec"][k, 500], 100.0, rtol=5e-3)


@pytest.mark.parametrize("shift", [-2.6, 0.0, 1.73, 3.0])
def test_trace_shift_recovers_offset(shift):
    rng = np.random.default_rng(2)
    tr = _traces()
    flux = rng.uniform(10, 1000, len(tr))
    flux[rng.choice(len(tr), 40, replace=False)] = 0.5   # some faint (sky) fibers
    img = _image(tr + shift, flux) + rng.normal(0, 0.05, (NY, NX))
    dy, ok = hist1d.trace_shift(img, tr)
    assert ok
    assert dy == pytest.approx(shift, abs=0.05)


def test_trace_shift_of_blank_image_is_not_measured():
    dy, ok = hist1d.trace_shift(np.zeros((NY, NX)), _traces())
    assert (dy, ok) == (0.0, False)


def _write_apz(path, reads, header=None):
    """Write reads (nread, ny, nx) in the .apz layout of utils/apzip.py."""
    reads = np.asarray(reads, np.int32)
    nread = len(reads)
    average = np.round((reads[-1] - reads[0]) / max(nread - 1, 1)).astype(np.int32)
    hdus = [fits.PrimaryHDU(header=header), fits.ImageHDU(average), fits.ImageHDU(reads[0])]
    hdus += [fits.ImageHDU(reads[j] - reads[j - 1] - average) for j in range(1, nread)]
    fits.HDUList(hdus).writeto(path)


def _ramp(rate, nread, bias=5000, clip=60000):
    """Raw reads (nread, NY, NX+512) of a constant rate, saturating at ``clip``."""
    full = np.zeros((NY, NX + 512))
    full[:, :NX] = rate
    j = np.arange(nread)[:, None, None]
    return np.minimum(np.round(bias + full[None] * j), clip).astype(np.int32)


def test_exposure_spectra_flags_and_repairs_saturation(tmp_path):
    """A trace whose last read saturates is flagged; fluxsat uses read 2 - read 1."""
    tr = _traces()
    flux = np.full(len(tr), 200.0)
    k = 100
    flux[k] = 60000.0   # peak ~24000 ADU/read: saturates after read 3
    rate = _image(tr, flux)
    f = str(tmp_path / "apR-b-00000001.apz")
    _write_apz(f, _ramp(rate, 6))
    out = hist1d.exposure_spectra(f, tr)
    assert out["nread"] == 6 and out["dyok"]
    assert out["nsat"][k] > 0
    assert out["nsat"][np.arange(len(tr)) != k].sum() == 0
    expect = flux * (hist1d.X1 - hist1d.X0)
    assert out["flux"][k] < 0.8 * expect[k]   # the core stopped growing (wings did not)
    assert out["fluxsat"][k] == pytest.approx(expect[k], rel=0.01)
    others = np.abs(np.arange(len(tr)) - k) > 1   # the next traces get some of its wings
    np.testing.assert_allclose(out["flux"][others], expect[others], rtol=0.01)


def test_exposure_with_two_reads_gives_zeros(tmp_path):
    f = str(tmp_path / "apR-b-00000002.apz")
    _write_apz(f, np.full((2, NY, NX + 512), 5000))
    out = hist1d.exposure_spectra(f, _traces())
    assert out["nread"] == 0 and not out["dyok"] and np.all(out["flux"] == 0)


class _Load:
    """The few ApLoad methods build_hist1d uses, in a temporary tree."""

    instrument = "apogee-n"

    def __init__(self, root):
        self.root = str(root)

    def filename(self, root, num=None, mjd=None, chip="a"):
        if root == "Hist1D":
            return os.path.join(self.root, "exp", f"apHist1D-{chip}-{mjd}.fits")
        if root == "Fiber":
            return os.path.join(self.root, "cal", f"apFiber-{chip}-{num:08d}.fits")
        if root == "R":
            return os.path.join(self.root, "raw", f"apR-{chip}-{num:08d}.apz")
        if root == "Dark":
            return os.path.join(self.root, "cal", f"apDark-{chip}-{num:08d}.fits")
        raise KeyError(root)


def _header(imagetyp, nread, second):
    h = fits.Header()
    h["DATE-OBS"] = f"2026-12-31T03:00:{second:02d}.000"
    h["NREAD"] = nread
    h["IMAGETYP"] = imagetyp
    return h


def test_build_hist1d_writes_and_reads_back(tmp_path):
    load = _Load(tmp_path)
    for d in ("exp", "cal", "raw"):
        os.makedirs(tmp_path / d)
    tr = _traces()
    dm.write_files(dm.Trace(trace=tr.astype(np.float32)), "Fiber", load.filename("Fiber", num=5, chip="b"))
    rng = np.random.default_rng(5)
    flux = rng.uniform(50, 500, len(tr))
    _write_apz(load.filename("R", num=11, chip="b"), _ramp(_image(tr + 1.2, flux), 5),
               _header("Object", 5, 10))
    _write_apz(load.filename("R", num=12, chip="b"), _ramp(np.zeros((NY, NX)), 4),
               _header("Dark", 4, 20))    # not lit: left out
    _write_apz(load.filename("R", num=13, chip="b"), _ramp(_image(tr, 2 * flux), 4),
               _header("QuartzFlat", 4, 30))
    written = hist1d.build_hist1d(60000, "b", load, fiberid=5)
    assert written == [load.filename("Hist1D", mjd=60000, chip="b")]
    back = dm.read_files("Hist1D", written[0])
    assert list(back.exposures["num"]) == [11, 13]
    np.testing.assert_allclose(back.exposures["dy"], [1.2, 0.0], atol=0.05)
    # to 2%: neighbors up to 10x brighter, and the .apz stores the average
    # read difference rounded to a whole ADU
    expect = flux * (hist1d.X1 - hist1d.X0)
    np.testing.assert_allclose(back.flux[0], expect, rtol=0.02)
    np.testing.assert_allclose(back.flux[1], 2 * expect, rtol=0.02)
    assert back.flux.shape == (2, 300) and back.nsat.dtype.kind == "i"
    assert int(back.header["FIBERID"]) == 5 and back.header["CHIP"] == "b"
    assert not back.spec
    # an existing file is kept unless clobber
    assert hist1d.build_hist1d(60000, "b", load, fiberid=5) == []
    assert hist1d.build_hist1d(60000, "b", load, fiberid=5, clobber=True, spectrum=True)
    back = dm.read_files("Hist1D", written[0])
    assert len(back.spec) == 2 and back.spec[0].shape == (300, NX)


def test_build_hist1d_night_without_lit_exposures(tmp_path):
    load = _Load(tmp_path)
    for d in ("exp", "cal", "raw"):
        os.makedirs(tmp_path / d)
    dm.write_files(dm.Trace(trace=_traces().astype(np.float32)), "Fiber",
                   load.filename("Fiber", num=5, chip="a"))
    _write_apz(load.filename("R", num=21, chip="a"), _ramp(np.zeros((NY, NX)), 4),
               _header("Dark", 4, 0))
    written = hist1d.build_hist1d(60001, "a", load, fiberid=5)
    back = dm.read_files("Hist1D", written[0])
    assert len(back.exposures) == 0 and back.flux is None


def test_build_hist1d_needs_the_fiber_file(tmp_path):
    load = _Load(tmp_path)
    with pytest.raises(FileNotFoundError):
        hist1d.build_hist1d(60000, "b", load, fiberid=7)


def test_night_fiber_reads_the_master_index(monkeypatch):
    from apogee_drp.apred.cal.history import night_fiber
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.setenv("APOGEE_DRP_DIR", root)
    assert night_fiber(SimpleNamespace(instrument="apogee-n"), 61000) == 53920003
    assert night_fiber(SimpleNamespace(instrument="apogee-s"), 61000) == 51480002
