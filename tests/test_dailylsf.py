"""Tests of the DailyLSF pieces that do not need a reduction tree."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

from apogee_drp.apred.cal.dailylsf import select_window, combine_window
from apogee_drp.utils.numerics import weighted_median
from apogee_drp.utils.joint_lsf import ChipAdjustedLSF
from apogee_drp.utils.native_lsf import NativeLSFCalibration, _visit_global_lsf_hdu
from apogee_drp.utils.pixel_lsf import NativePixelLSF
from apogee_drp.datamodel.products import _dailylsf_files


def reference_model(npix=256, seed=0):
    rng = np.random.default_rng(seed)
    coefficients = np.zeros((6, 4))
    coefficients[0, :2] = [1.2, 0.05]          # sigma
    coefficients[1:4, 0] = rng.normal(0, 0.02, 3)  # H3..H5
    coefficients[4, 0] = 0.05                  # wing fraction
    coefficients[5, :2] = [3.0, 0.1]           # wing sigma
    offsets = np.array([-1.5 * npix, -0.5 * npix, 0.5 * npix])
    return NativePixelLSF(coefficients, 0.0, 1.5 * npix, 5, {}, offsets, npix)


class SelectWindow(unittest.TestCase):
    def test_nearest_seven_like_dailywave(self):
        nights = np.arange(100, 121)
        fractions = np.zeros((len(nights), 3))
        chosen, cuts = select_window(110, nights, fractions)
        self.assertEqual(chosen, list(range(107, 114)))  # +-3 nights
        self.assertEqual(cuts, [])
        # Daily processing: no later nights yet, so the window trails.
        chosen, _ = select_window(110, nights[nights <= 110], fractions[nights <= 110])
        self.assertEqual(chosen, list(range(104, 111)))

    def test_no_averaging_across_a_jump(self):
        nights = np.arange(100, 121)
        fractions = np.zeros((len(nights), 3))
        fractions[nights >= 112, 1] = 0.02     # chip b broadens 2% from night 112
        chosen, cuts = select_window(110, nights, fractions)
        self.assertEqual(cuts, [112])
        self.assertTrue(max(chosen) < 112)
        chosen, _ = select_window(113, nights, fractions)
        self.assertTrue(min(chosen) >= 112)
        # A single outlier night is not a jump.
        spike = np.zeros((len(nights), 3))
        spike[nights == 112, 1] = 0.02
        self.assertEqual(select_window(110, nights, spike)[1], [])


class Combine(unittest.TestCase):
    def test_weighted_median_prefers_fpi(self):
        relative = np.zeros((4, 300, 3))
        relative[0] = 0.010   # FPI
        relative[1] = 0.011   # FPI
        relative[2] = 0.012   # FPI
        relative[3] = 0.050   # arc, far off: low weight, does not pull the median
        sources = ["FPI", "FPI", "FPI", "ARC"]
        offset, nnight = combine_window(relative, sources)
        np.testing.assert_allclose(offset, 0.011)
        self.assertTrue(np.all(nnight == 4))
        relative[:, 5] = np.nan
        offset, nnight = combine_window(relative, sources)
        self.assertTrue(np.all(np.isnan(offset[5])))
        self.assertEqual(nnight[5], 0)

    def testweighted_median(self):
        v = np.array([[1.0], [2.0], [10.0]])
        self.assertEqual(weighted_median(v, [1, 1, 1])[0], 2.0)
        self.assertEqual(weighted_median(v, [1, 0.1, 5])[0], 10.0)


class DailyLSFFile(unittest.TestCase):
    def test_global_lsf_round_trip_and_standard_layout(self):
        npix = 256
        models, status = {}, {}
        for fiber in (10, 150, 290):
            ref = reference_model(npix, seed=fiber)
            m = ChipAdjustedLSF(ref, [[0.0], [0.02], [-0.01]], True)
            m.diagnostics = dict(dailylsf=dict(mjd=61385))
            models[fiber], status[fiber] = m, "OK"
        cal = NativeLSFCalibration(models, status, {})
        back = NativeLSFCalibration.from_hdul(fits.HDUList([fits.PrimaryHDU(), cal.global_hdu()]))
        for fiber, m in models.items():
            self.assertIs(type(back.models[fiber]), ChipAdjustedLSF)
            for chip in range(3):
                np.testing.assert_allclose(back.models[fiber].parameters(chip), m.parameters(chip))
            self.assertEqual(back.models[fiber].diagnostics["dailylsf"]["mjd"], 61385)
        with TemporaryDirectory() as d:
            d = Path(d)
            waves = []
            for chip in "abc":
                path = d / f"apWave-{chip}-61385.fits"
                wave = np.tile(np.linspace(15100, 15800, npix), (300, 1))
                fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((14, 300)), name="WAVEPARS"),
                              fits.ImageHDU(wave, name="WAVELENGTH")]).writeto(path)
                waves.append(str(path))
            outputs = [str(d / f"apLSF-{c}-61385.fits") for c in "abc"]
            extra = fits.BinTableHDU.from_columns([fits.Column("FIBER", "J", array=[1])], name="DAILY_LSF")
            cal.write(waves, outputs, extra_hdus=[extra], header_cards={"LSFTYPE": "DAILY"})
            for chip, path in enumerate(outputs):
                with fits.open(path) as h:
                    self.assertEqual(h[0].header["LSFTYPE"], "DAILY")
                    self.assertIn("DAILY_LSF", h)
                    pars = h[0].data
                    # Standard per-chip GH vectors, same length as the reference's.
                    ref = reference_model(npix, seed=150)
                    self.assertEqual(np.sum(np.isfinite(pars[:, 300 - 150])), len(ref.parameters(chip)))
                    np.testing.assert_allclose(
                        pars[: len(ref.parameters(chip)), 300 - 150], models[150].parameters(chip))
            hdu = _visit_global_lsf_hdu(outputs, 150)
            one = NativeLSFCalibration.from_hdul(fits.HDUList([fits.PrimaryHDU(), hdu]))
            np.testing.assert_allclose(one.models[150].parameters(1), models[150].parameters(1))


class Products(unittest.TestCase):
    def test_dailylsf_names_are_unpadded_mjds(self):
        class Load:
            def filename(self, root, num=None, mjd=None, chip=None):
                return {c: f"/r/cal/apogee-n/lsf/apLSF-{c}-{int(num):08d}.fits" for c in chip}
        files = _dailylsf_files(Load(), 61385, 61385)
        self.assertEqual([Path(f).name for f in files],
                         ["apLSF-a-61385.fits", "apLSF-b-61385.fits", "apLSF-c-61385.fits"])


if __name__ == "__main__":
    unittest.main()


def test_monitor_table_round_trip_through_the_datamodel(tmp_path):
    # apLSFMon is written and read with dm (layout "LSFMon"); EXTNAME and the
    # on-disk upper-case columns match the tables written before.
    from astropy.io import fits
    from apogee_drp.apred.cal.dailylsf import read_monitor, write_monitor

    path = tmp_path / "lsf" / "apLSFMon-FPI-53780015-61381.fits"
    res = dict(a=np.array([0.01, -0.02, 0.03]), scale=np.array([1.01, 0.99, 1.02]),
               nlines=120, chi2=1.3, nexp=4)
    results = [(1, "OK", res), (2, "FAILED: RuntimeError('x')", None), (3, "OK", res)]
    nok = write_monitor(path, results, mjd=61381, refid=53780015, source="FPI",
                        frames=[58190009, 58190010])
    assert nok == 2
    with fits.open(path, checksum=True) as h:
        assert h[1].header["EXTNAME"] == "LSF_MONITOR"
        assert "SIGMA_OFFSET" in h[1].columns.names
    m = read_monitor(path)
    assert (m["mjd"], m["refid"], m["source"], m["nfibok"]) == (61381, 53780015, "FPI", 2)
    assert m["frames"] == "58190009,58190010" and m["medlines"] == 120
    np.testing.assert_allclose(m["offset"][0], res["a"])
    assert np.isnan(m["offset"][1]).all() and np.isnan(m["offset"][3]).all()
    assert m["status"][1].startswith("FAILED") and m["status"][3] == "NOT_MEASURED"
