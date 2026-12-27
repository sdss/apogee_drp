"""Tests for :mod:`apogee_drp.apred.traceextract` (ap2dproc extraction types 1-3).

Small synthetic frames: a few Gaussian traces over the full 2048 columns
(type 3 only fits columns 4-2040 of a 2048-column chip, as IDL) and few rows.
"""

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import traceextract as ex
from apogee_drp.apred import ap2d
from tests.test_ap2d import prepare_inputs

NX = 2048
NY = 48
CEN = np.array([8.3, 15.1, 21.8, 28.6, 35.2, 41.9])
AMP = np.linspace(1000., 4000., len(CEN))
SIG = 1.1


def gauss_frame(cen=CEN, amp=AMP, sig=SIG, ny=NY, nx=NX, shift=0.0, sampled=False):
    """Noise-free image of Gaussian traces (area = amp) at rows cen+shift."""
    y = np.arange(ny, dtype=np.float64)[:, None]
    im = np.zeros((ny, nx))
    for c, a in zip(cen, amp):
        if sampled:
            # the 5-point sub-pixel sampling of idlspec2d ProfileGauss
            prof = np.mean([np.exp(-0.5*((c+shift-y+f)/sig)**2) for f in (-0.4, -0.2, 0, 0.2, 0.4)], axis=0)
            prof = prof/np.sqrt(6.2832*sig*sig)
        else:
            prof = np.exp(-0.5*((y-c-shift)/sig)**2)/np.sqrt(2*np.pi)/sig
        im += a*prof
    return im.astype(np.float32)


def trace_table(cen=CEN, fwhm=2.355*SIG):
    tr = np.zeros(len(cen), dtype=[('coef', 'f4', (3,)), ('fwhm', 'f4'), ('gaussy', 'f4')])
    tr['coef'][:, 0] = cen
    tr['fwhm'] = fwhm
    tr['gaussy'] = cen
    return tr


def chip(im, err=None, mask=None):
    if err is None:
        err = np.sqrt(np.maximum(im, 0) + 25).astype(np.float32)
    if mask is None:
        mask = np.zeros(im.shape, np.int16)
    return {'flux': im, 'err': err, 'mask': mask}


# 1. Reader --------------------------------------------------------------

class TestReadPSFCalibration:
    def write(self, path, idl=True):
        tr = trace_table()
        hdus = [fits.PrimaryHDU(header=fits.Header({'LN2LEVEL': 80.0})),
                fits.BinTableHDU(tr), fits.ImageHDU(np.ones((NY, NX), np.float32))]
        coef = np.zeros((len(CEN), 3))
        coef[:, 0] = CEN
        th = fits.Header()
        wh = fits.Header()
        if idl:
            th.update(FUNC='poly', XMIN=0.0, XMAX=2047.0)
            wh.update(FUNC='legendre', XMIN=0.0, XMAX=2047.0, PROFTYPE=3)
        hdus += [fits.ImageHDU(coef, th), fits.ImageHDU(np.ones_like(coef), wh)]
        fits.HDUList(hdus).writeto(path)

    def test_idl_layout(self, tmp_path):
        self.write(tmp_path/'p.fits', idl=True)
        p = ex.read_psf_calibration(tmp_path/'p.fits')
        assert p['header']['LN2LEVEL'] == 80.0
        assert np.allclose(p['trace']['coef'][:, 0], CEN)
        assert p['image'].shape == (NY, NX)
        assert p['traceset']['func'] == 'poly'
        assert p['widthset']['proftype'] == 3
        assert np.allclose(ex.traceset2xy(p['traceset'])[100], CEN)

    def test_python_layout_without_func(self, tmp_path):
        self.write(tmp_path/'p.fits', idl=False)
        p = ex.read_psf_calibration(tmp_path/'p.fits')
        assert p['traceset']['func'] == 'xpoly'
        assert 'proftype' not in p['widthset']

    def test_upper_case_columns_are_lowered(self, tmp_path):
        tr = np.zeros(2, dtype=[('COEF', 'f4', (3,)), ('FWHM', 'f4')])
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(tr)]).writeto(tmp_path/'p.fits')
        p = ex.read_psf_calibration(tmp_path/'p.fits')
        assert 'coef' in p['trace'].dtype.names
        assert p['image'] is None and p['traceset'] is None


# 2. imdrizzle ---------------------------------------------------------------

class TestImdrizzle:
    def test_integer_shift_is_roll(self):
        im = np.random.default_rng(0).random((10, 12)).astype(np.float32)
        assert np.array_equal(ex.imdrizzle(im, 2, -3), np.roll(im, (-3, 2), axis=(0, 1)))

    def test_fractional_shift_conserves_flux_and_moves_centroid(self):
        im = np.zeros((20, 5), np.float32)
        im[8] = 1.0
        out = ex.imdrizzle(im, 0.0, 0.3)
        assert np.isclose(out.sum(), im.sum())
        y = np.arange(20)
        assert np.isclose(np.sum(y*out[:, 0]), 8.3, atol=1e-6)
        assert np.isclose(out[8, 0], 0.7) and np.isclose(out[9, 0], 0.3)

    def test_negative_fraction(self):
        im = np.zeros((20, 3), np.float32)
        im[8] = 1.0
        out = ex.imdrizzle(im, 0.0, -0.25)
        assert np.isclose(np.sum(np.arange(20)*out[:, 0]), 7.75)


# 3. traceset2xy -------------------------------------------------------------

class TestTraceset2xy:
    def test_scaled_poly_matches_pixel_poly(self):
        # IDL apmkpsf refits the x-pixel trace polynomial in x scaled to [-1,1]
        x = np.arange(NX, dtype=float)
        ypix = 20 + 3e-3*x - 1e-6*x**2
        xvec = 2*(x-1023.5)/2047.
        coef = np.polynomial.polynomial.polyfit(xvec, ypix, 2)
        t = {'func': 'poly', 'xmin': 0., 'xmax': 2047., 'coeff': coef[None, :]}
        assert np.allclose(ex.traceset2xy(t)[:, 0], ypix, atol=1e-4)
        t2 = {'func': 'xpoly', 'xmin': 0., 'xmax': 2047., 'coeff': np.array([[20, 3e-3, -1e-6]])}
        assert np.allclose(ex.traceset2xy(t2)[:, 0], ypix, atol=1e-4)

    def test_legendre(self):
        t = {'func': 'legendre', 'xmin': 0., 'xmax': 2047., 'coeff': np.array([[1.0, 0.5, 0.25]])}
        xvec = 2*(np.arange(NX)-1023.5)/2047.
        expect = 1.0 + 0.5*xvec + 0.25*0.5*(3*xvec**2-1)
        out = ex.traceset2xy(t)
        assert out.dtype == np.float32 and out.shape == (NX, 1)
        assert np.allclose(out[:, 0], expect, atol=1e-6)

    def test_unknown_function(self):
        with pytest.raises(ValueError):
            ex.traceset2xy({'func': 'spline', 'xmin': 0, 'xmax': 9, 'coeff': np.ones((1, 2))})


# 4. Type 1: boxcar ---------------------------------------------------------

class TestBoxcar:
    def test_flux_error_mask(self):
        im = gauss_frame()
        err = np.full(im.shape, 2.0, np.float32)
        mask = np.zeros(im.shape, np.int16)
        mask[15, 100] = 4          # inside trace 1
        mask[14, 100] = 1          # inside trace 1
        mask[0, 100] = 8           # outside every window
        out = ex.boxcar_extract(chip(im, err, mask), trace_table())
        assert out['flux'].shape == (NX, len(CEN))
        # window +/- FWHM (2.6 px) holds ~99.5% of a Gaussian's flux
        assert np.allclose(out['flux'][100]/AMP, 1.0, atol=0.01)
        # error added in quadrature over the window rows
        tr = trace_table()
        nrow = np.ceil(CEN+tr['fwhm']) - np.floor(CEN-tr['fwhm']) + 1
        assert np.allclose(out['err'][100], 2*np.sqrt(nrow))
        assert out['mask'][100, 1] == 5 and out['mask'][100, 0] == 0
        assert out['mask'][101, 1] == 0

    def test_fiber_subset(self):
        out = ex.boxcar_extract(chip(gauss_frame()), trace_table(), fibers=[2, 4])
        full = ex.boxcar_extract(chip(gauss_frame()), trace_table())
        assert np.array_equal(out['flux'], full['flux'][:, [2, 4]])


# 5. Type 2: PSF image ------------------------------------------------------

class TestPSFImage:
    def psfim(self):
        return gauss_frame(amp=np.ones(len(CEN)))

    def test_exact_on_noise_free_frame(self):
        im = gauss_frame()
        out, model = ex.psfimage_extract(chip(im), trace_table(), self.psfim())
        # the summed PSF image also holds the neighbours' wings: ~1e-4 bias
        assert np.allclose(out['flux'][10:-10]/AMP, 1.0, rtol=2e-4)
        assert model.shape == im.shape
        # (the summed PSF image includes the neighbours' wings, so the model
        # is only close to the data at the trace centres)
        rows = np.round(CEN).astype(int)
        assert np.allclose(model[rows, 100], im[rows, 100], rtol=0.01)

    def test_cosmic_ray_is_rejected(self):
        im = gauss_frame()
        im[22, 500] += 5000.       # on trace 2
        out, _ = ex.psfimage_extract(chip(im), trace_table(), self.psfim())
        assert np.isclose(out['flux'][500, 2]/AMP[2], 1.0, rtol=5e-4)
        box = ex.boxcar_extract(chip(im), trace_table())
        assert box['flux'][500, 2] > 1.5*AMP[2]

    def test_no_signal_flagged(self):
        im = gauss_frame()
        psfim = self.psfim()
        psfim[:, 300] = 0.0        # no PSF -> no good pixels in that column
        out, _ = ex.psfimage_extract(chip(im), trace_table(), psfim)
        assert np.all(out['flux'][300] == 0)
        assert np.all(out['err'][300] == 1e9)
        assert np.all(out['mask'][300] & 16)


# 6. Type 3: Gaussian PSF fitting ------------------------------------------

class TestGaussFit:
    def _grid(self, sig=SIG, ntrace=len(CEN)):
        xsol = np.tile(CEN[:ntrace], (NX, 1)).astype(np.float32)
        sigma = np.full_like(xsol, sig)
        return xsol, sigma

    def test_recovers_amplitudes_proftype1(self):
        im = gauss_frame(sampled=True)
        xsol, sigma = self._grid()
        out, model = ex.gaussfit_extract(chip(im), xsol, sigma, proftype=1)
        assert np.allclose(out['flux'][4:2040]/AMP, 1.0, rtol=1e-4)
        assert np.max(np.abs(model[:, 4:2041]-im[:, 4:2041])) < 1e-4*im.max()   # profiles end at 5 sigma
        # reference-pixel columns are bad
        assert np.all(out['flux'][:4] == 0) and np.all(out['mask'][2040:] == 1)
        assert np.all(out['err'][:4] == ex.BADERR)
        assert np.all(out['mask'][4:2040] == 0)

    def test_error_matches_noise(self):
        rng = np.random.default_rng(3)
        im = gauss_frame(sampled=True)
        err = np.sqrt(im+25).astype(np.float32)
        noisy = (im + rng.normal(size=im.shape)*err).astype(np.float32)
        xsol, sigma = self._grid()
        out, _ = ex.gaussfit_extract(chip(noisy, err), xsol, sigma, proftype=1)
        f = out['flux'][4:2040]
        assert np.allclose(np.median(f, axis=0)/AMP, 1.0, atol=0.01)
        ratio = np.std(f, axis=0)/np.median(out['err'][4:2040], axis=0)
        assert np.all((ratio > 0.85) & (ratio < 1.15))

    def test_masked_pixels_and_background(self):
        im = gauss_frame(sampled=True) + np.float32(30.0)
        mask = np.zeros(im.shape, np.int16)
        im[15, 700] = 1e5
        mask[15, 700] = 1          # bad pixel: masked, not fit
        xsol, sigma = self._grid()
        out, _ = ex.gaussfit_extract(chip(im, mask=mask), xsol, sigma, proftype=1, npoly=1)
        assert np.allclose(out['flux'][4:2040]/AMP, 1.0, rtol=1e-3)

    def test_profile_types_run(self):
        im = gauss_frame()
        xsol, sigma = self._grid(sig=0.9)
        for proftype in (2, 3, 4, 6, 7, 10):
            out, _ = ex.gaussfit_extract(chip(im), xsol, sigma, proftype=proftype)
            assert np.all(np.isfinite(out['flux']))
            assert np.allclose(np.median(out['flux'][4:2040], axis=0)/AMP, 1.0, atol=0.1)
        with pytest.raises(NotImplementedError):
            ex.gaussfit_extract(chip(im), xsol, sigma, proftype=5)

    def test_c_port_matches_dense_least_squares(self):
        # One row, traces far apart (no overlap beyond the next fiber), a
        # quadratic background: the banded Cholesky must equal a dense solve.
        rng = np.random.default_rng(5)
        ny = 60
        cen = np.array([10.2, 22.7, 35.1, 47.6], np.float32)
        sig = np.full(4, 1.3, np.float32)
        x = np.arange(ny, dtype=np.float32)
        npoly = 3
        ans = np.zeros(4+npoly, np.float32)
        ia = np.ones(4+npoly, np.int64)
        p = np.zeros(4+npoly, np.float32)
        img = (rng.random(ny)*100).astype(np.float32)
        ivar = (rng.random(ny)+0.5).astype(np.float32)
        ymod, part, full = ex._extract_row_c(x, img, ivar, 4, npoly, cen, sig, 1,
                                             np.array([0.1, 0.6, 0.6], np.float32), 1, 1, ans, ia, p)
        # dense design matrix with the same profiles (5-point sampling, +/-5 sigma)
        A = np.zeros((ny, 4+npoly))
        for i in range(4):
            lo, hi = ex._find_xlimits(x, cen, sig, np.float32(5.0))
            rows = np.arange(lo[i], hi[i]+1)
            prof = np.mean([np.exp(-0.5*((cen[i]-rows+f)/sig[i])**2) for f in (-0.4, -0.2, 0, 0.2, 0.4)], axis=0)
            A[rows, i] = prof/np.sqrt(6.2832*sig[i]**2)
        xn = (2*x-(ny-1))/(ny-1)
        A[:, 4:] = np.polynomial.chebyshev.chebvander(xn, npoly-1)
        W = np.sqrt(ivar)[:, None]
        sol = np.linalg.lstsq(A*W, img*W[:, 0], rcond=None)[0]
        assert np.allclose(ans, sol, rtol=2e-3, atol=2e-2)
        assert np.allclose(ymod, A @ ans, atol=1e-2)
        assert not part.any() and not full.any()

    def test_trace_off_detector_is_fully_rejected(self):
        im = gauss_frame()
        xsol, sigma = self._grid()
        xsol[:, -1] = NY + 20.0    # last trace off the rows
        out, _ = ex.gaussfit_extract(chip(im), xsol, sigma, proftype=1)
        assert np.all(out['flux'][4:2040, -1] == 0)
        assert np.all(out['mask'][:, -1] == 1)


# 7. Recentering -------------------------------------------------------------

class TestRecenter:
    @pytest.mark.parametrize('shift', [0.0, 0.35, -0.6])
    def test_fit_shift(self, shift):
        cen = np.arange(8.0, 300.0, 6.5)
        im = gauss_frame(cen=cen, amp=np.full(len(cen), 3000.), ny=310, shift=shift)
        xs = ex.recenter_fit_shift(im, trace_table(cen=cen), 1)
        assert abs(xs-shift) < 0.1

    def test_dark_gives_zero(self):
        im = np.random.default_rng(1).normal(size=(310, NX)).astype(np.float32)
        assert ex.recenter_fit_shift(im, trace_table(), 0) == 0.0

    def test_ln2(self):
        h1 = fits.Header({'LN2LEVEL': 80.0})
        h2 = fits.Header({'LN2LEVEL': 90.0})
        assert np.isclose(ex.recenter_ln2_shift(h1, h2), -0.117597)
        assert ex.recenter_ln2_shift(fits.Header(), h2) is None


# ---------------------------------------------------------------------------
# Extraction types 1-3 end to end, on a synthetic frame and apPSF file
# ---------------------------------------------------------------------------

TCEN = 8.3 + 6.7*np.arange(16)    # recenterfit needs > 20 rows with fiber light
TAMP = np.linspace(1000., 3000., len(TCEN))
TSIG = 1.0
TNY, TNX = 116, 2048


def synthetic_profiles(shift=0.0, amp=TAMP):
    y = np.arange(TNY, dtype=float)[:, None]
    prof = [np.mean([np.exp(-0.5*((c+shift-y+f)/TSIG)**2) for f in (-0.4, -0.2, 0, 0.2, 0.4)], axis=0)
            / np.sqrt(6.2832*TSIG**2) for c in TCEN]
    return sum(a*p for a, p in zip(amp, prof)) + np.zeros((TNY, TNX))


def write_synthetic_psf(filename, ln2level=80.0):
    """apPSF in the IDL layout: TRACE, PSF image, TRACESET (scaled poly), WIDTHSET."""
    trace = np.zeros(len(TCEN), dtype=[("FIBER", "i2"), ("COEF", "f4", (5,)), ("FWHM", "f4"), ("GAUSSY", "f4")])
    trace["FIBER"] = np.arange(len(TCEN))
    trace["COEF"][:, 0] = TCEN
    trace["FWHM"] = 2.355*TSIG
    trace["GAUSSY"] = TCEN
    coef = np.zeros((len(TCEN), 5))
    coef[:, 0] = TCEN
    tset = fits.ImageHDU(coef, fits.Header({"FUNC": "poly", "XMIN": 0.0, "XMAX": 2047.0}))
    wset = fits.ImageHDU(np.c_[np.full(len(TCEN), TSIG), np.zeros((len(TCEN), 4))],
                         fits.Header({"FUNC": "legendre", "XMIN": 0.0, "XMAX": 2047.0, "PROFTYPE": 1}))
    psfim = synthetic_profiles(amp=np.ones(len(TCEN))).astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({"LN2LEVEL": ln2level})), fits.BinTableHDU(trace),
                  fits.ImageHDU(psfim), tset, wset]).writeto(filename, overwrite=True)


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch):
    load, inpfile, psffile, outdir, calls = prepare_inputs(tmp_path, monkeypatch)
    del calls
    monkeypatch.undo()   # use the real fits.getdata / read_psf_calibration
    monkeypatch.setenv("APOGEE_LOCALDIR", str(tmp_path / "local"))
    monkeypatch.setattr(ap2d.lock, "lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(ap2d.plan, "getgitvers", lambda: "test-version")
    write_synthetic_psf(load.filename("PSF", num=456))

    def set_frame(shift=0.0, ln2level=80.0):
        frame = {}
        for ch in "abc":
            flux = synthetic_profiles(shift=shift).astype(np.float32)
            err = np.sqrt(flux + 25).astype(np.float32)
            header = fits.Header({"NREAD": 4, "IMAGETYP": "object", "LN2LEVEL": ln2level})
            frame[ch] = fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(flux),
                                      fits.ImageHDU(err), fits.ImageHDU(np.zeros((TNY, TNX), np.int16))])
        load.frame = frame
    set_frame()
    return load, inpfile, psffile, outdir, set_frame


class TestTraceExtractionTypes:
    @pytest.mark.parametrize("extract_type", [1, 2, 3])
    def test_types_recover_flux_and_write_1d(self, synthetic_run, extract_type):
        load, inpfile, psffile, outdir, set_frame = synthetic_run
        output, models = ap2d.ap2dproc(str(inpfile), str(psffile), extract_type=extract_type, load=load,
                                       outdir=str(outdir), chips=[1], silent=True)
        out = output[1]
        assert out["header"]["EXTRTYPE"] == extract_type
        assert out["flux"].shape == (TNX, len(TCEN))
        tol = 0.01 if extract_type == 1 else 1e-3
        assert np.allclose(np.median(out["flux"][4:2040], axis=0)/TAMP, 1.0, rtol=tol)
        with fits.open(outdir / "ap1D-b-00000123.fits") as hdul:
            assert hdul[1].data.shape == (len(TCEN), TNX)
        if extract_type == 1:
            assert models is None
        else:
            assert models[1].shape == (TNY, TNX)

    @pytest.mark.parametrize("extract_type", [1, 2, 3])
    def test_recenterfit_follows_shifted_traces(self, synthetic_run, extract_type):
        load, inpfile, psffile, outdir, set_frame = synthetic_run
        set_frame(shift=0.4)
        plain, _ = ap2d.ap2dproc(str(inpfile), str(psffile), extract_type=extract_type, load=load,
                                 outdir=str(outdir), chips=[1], nowrite=True, silent=True)
        shifted, _ = ap2d.ap2dproc(str(inpfile), str(psffile), extract_type=extract_type, load=load,
                                   outdir=str(outdir), chips=[1], nowrite=True, silent=True, recenterfit=True)
        head = shifted[1]["header"]
        assert any("RECENTERFIT set" in str(h) for h in head["HISTORY"])
        err_plain = np.abs(np.median(plain[1]["flux"][4:2040], axis=0)/TAMP - 1)
        err_shift = np.abs(np.median(shifted[1]["flux"][4:2040], axis=0)/TAMP - 1)
        # The measured shift is ~0.35 (unit-width template).  Type 2 then
        # uses a drizzled (slightly broadened) PSF image, whose shape
        # mismatch at this S/N makes the 5-sigma clip drop some core
        # pixels (as in IDL), so it improves on average only.
        if extract_type != 1:   # the boxcar barely changes with a 0.4 px shift
            assert np.median(err_shift) < 0.5*np.median(err_plain)
        assert np.median(err_shift) < 0.01
        assert np.all(err_shift < (0.15 if extract_type == 2 else 0.02))

    def test_recenterln2_shift_in_history(self, synthetic_run):
        load, inpfile, psffile, outdir, set_frame = synthetic_run
        set_frame(ln2level=90.0)
        out, _ = ap2d.ap2dproc(str(inpfile), str(psffile), extract_type=2, load=load,
                               outdir=str(outdir), chips=[1], nowrite=True, silent=True, recenterln2=True)
        assert any("RECENTERLN2 set, shifting traces by -0.118" in str(h) for h in out[1]["header"]["HISTORY"])

    def test_fiber_subset(self, synthetic_run):
        load, inpfile, psffile, outdir, set_frame = synthetic_run
        out, _ = ap2d.ap2dproc(str(inpfile), str(psffile), extract_type=3, load=load, outdir=str(outdir),
                               chips=[1], nowrite=True, silent=True, fibers=[1, 3])
        assert out[1]["flux"].shape == (TNX, 2)
        assert np.allclose(np.median(out[1]["flux"][4:2040], axis=0)/TAMP[[1, 3]], 1.0, rtol=0.05)
