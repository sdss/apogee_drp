"""Joint line-source fitting must keep intrinsic FPI width out of the LSF export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.integrate import quad
from astropy.io import fits
from astropy.table import Table
from apogee_drp.utils.joint_lsf import (
    broadened_profile,
    fit_joint_native,
    fit_fpi_native,
    fit_fpi_width_update,
    fit_width_scale,
    scaled_width_lsf,
    load_fpi_windows,
    JointProfile,
    JointLines,
    ChipScaledLSF,
    ChipAdjustedLSF,
)
from apogee_drp.utils.calibration_lsf import edge_profile
from apogee_drp.utils.pixel_lsf import NativePixelLSF
from apogee_drp.utils.native_lsf import NativeLSFCalibration


def synthetic_files(
    root, kind="lorentzian", width=1.3, noise=10.0, npix=512, sky_centers=None
):
    rng = np.random.default_rng(21)
    fiber = 22
    row = 300 - fiber
    offsets = np.array([-1800.0, -700.0, 400.0])
    co = np.zeros((6, 2))
    co[:, 0] = [1.1, 0.02, -0.015, 0.008, 0.035, 3.8]
    co[0, 1] = 0.07
    co[2, 1] = 0.01
    true = NativePixelLSF(co, -450.0, 1800.0, 5, {"fiber": fiber}, offsets, npix)
    skyfiles = []
    fpifiles = []
    skyrows = []
    fpirows = []
    peaks = []
    for chip in range(3):
        pixel = np.arange(npix)
        wave = (17000 - chip * 1000) - (0.34 - 0.025 * chip) * pixel
        sky = np.full(npix, 70.0)
        fpi = np.full(npix, 85.0)
        for j, center in enumerate(
            [55.13, 150.29, 249.41, 350.17, 451.33]
            if sky_centers is None
            else sky_centers
        ):
            c = center + offsets[chip]
            area = 35000 * (1 + 0.15 * np.sin(j))
            sky += (
                area
                * edge_profile(
                    (pixel - 0.5 + offsets[chip])[None, :],
                    (pixel + 0.5 + offsets[chip])[None, :],
                    np.array([c]),
                    true.fields(np.array([c])),
                    5,
                )[0]
            )
            skyrows.append(
                (
                    chip * 100 + j,
                    "abc"[chip],
                    float(np.interp(center, pixel, wave)),
                    1,
                    0,
                    0.0,
                )
            )
        for j, center in enumerate(np.arange(30.27, npix - 20, 14.2)):
            area = 42000 * (1 + 0.25 * np.sin(j * 0.7))
            c = center + offsets[chip]
            ww = float(np.interp(center, pixel, wave))
            dv = 299792.458 * abs(
                float(np.interp(center, pixel, np.gradient(np.log(wave))))
            )
            fwhm = width * (ww / 16000) / dv
            fpi += (
                area
                * broadened_profile(
                    (pixel - 0.5 + offsets[chip])[None, :],
                    (pixel + 0.5 + offsets[chip])[None, :],
                    np.array([c]),
                    true.fields(np.array([c])),
                    5,
                    fwhm,
                    kind,
                )[0]
            )
            # Deliberately shift catalog wavelengths; saved Gaussian centers
            # initialize peaks independently and fitted centers stay free.
            fpirows.append((chip * 100 + j, "abc"[chip], center, ww + 0.15))
            peaks.append((row, "abc"[chip], True, [area, center + 0.07, 1.2, 85.0]))
        for isfpi, flux, paths in [(False, sky, skyfiles), (True, fpi, fpifiles)]:
            flux = flux + rng.normal(0, noise, npix)
            data = np.zeros((300, npix), np.float32)
            data[row] = flux
            error = np.ones_like(data) * 1e10
            error[row] = noise
            mask = np.zeros_like(data, dtype=np.int32)
            w = np.tile(wave, (300, 1))
            header = fits.Header(
                {
                    "DATE-OBS": "2026-09-16T23:48:00",
                    "EXPTYPE": "ARCLAMP" if isfpi else "OBJECT",
                }
            )
            coefficients = np.zeros((14, 300))
            coefficients[0] = offsets[chip]
            h = fits.HDUList(
                [
                    fits.PrimaryHDU(header=header),
                    fits.ImageHDU(data),
                    fits.ImageHDU(error),
                    fits.ImageHDU(mask),
                    fits.ImageHDU(w),
                    fits.ImageHDU(coefficients),
                ]
            )
            path = root / f'{"fpi" if isfpi else "sky"}-ap1D-{chip}.fits'
            h.writeto(path)
            paths.append(path)
    skycat = Table(
        rows=skyrows, names=["ID", "CHIP", "WAVE", "USELSF", "DOUBLET", "DBL_WSEP"]
    )
    fpicat = Table(rows=fpirows, names=["ID", "CHIP", "X", "WAVE"])
    peak = Table(rows=peaks, names=["row", "chip", "success", "pars"])
    return true, skyfiles, fpifiles, skycat, fpicat, peak


class JointTests(unittest.TestCase):
    def test_intrinsic_profiles_and_derivatives(self):
        center = np.array([0.17])
        pixel = np.arange(-8, 9)[None, :]
        lo = pixel - 0.5
        hi = pixel + 0.5
        fields = np.array([[1.1], [0.02], [-0.03], [0.01], [0.04], [4.0]])
        for kind in ["lorentzian", "gaussian"]:
            v, j, dc, dw = broadened_profile(
                lo, hi, center, fields, 5, 0.27, kind, True
            )
            for axis in range(6):
                plus = fields.copy()
                minus = fields.copy()
                plus[axis] += 1e-5
                minus[axis] -= 1e-5
                numeric = (
                    broadened_profile(lo, hi, center, plus, 5, 0.27, kind)
                    - broadened_profile(lo, hi, center, minus, 5, 0.27, kind)
                ) / 2e-5
                np.testing.assert_allclose(j[:, :, axis], numeric, atol=2e-7)
            numeric = (
                broadened_profile(lo, hi, center, fields, 5, 0.27001, kind)
                - broadened_profile(lo, hi, center, fields, 5, 0.26999, kind)
            ) / 2e-5
            np.testing.assert_allclose(dw, numeric, atol=2e-7)
            np.testing.assert_allclose(
                broadened_profile(lo, hi, center, fields, 5, 0, kind),
                edge_profile(lo, hi, center, fields, 5),
                atol=1e-12,
            )
        # Independent quadrature of the original GH model with a Cauchy line.
        for p in [-3, 0, 2, 30]:
            target = broadened_profile(
                np.array([[p - 0.5]]),
                np.array([[p + 0.5]]),
                center,
                fields,
                5,
                0.27,
                "lorentzian",
            )[0, 0]
            expected = quad(
                lambda t: edge_profile(
                    np.array([[p - 0.5]]), np.array([[p + 0.5]]), center + t, fields, 5
                )[0, 0]
                * 0.135
                / (np.pi * (t * t + 0.135**2)),
                -np.inf,
                np.inf,
                epsabs=1e-10,
            )[0]
            self.assertAlmostEqual(target, expected, places=8)

    def test_joint_fit_recovers_intrinsic_width_and_instrumental_shape(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            model, lines, evaluator = fit_joint_native(
                sky,
                fpi,
                fiber=22,
                line_catalog=sc,
                fpi_catalog=fc,
                fpi_peak_table=peaks,
                degree=1,
                horder=5,
                max_fpi_lines_per_chip=12,
                max_nfev=160,
            )
            info = model.diagnostics["joint_fpi"]
            self.assertAlmostEqual(info["fwhm_kms_at_reference"], 1.3, delta=0.15)
            x = np.concatenate(
                [np.linspace(o + 30, o + 480, 12) for o in true.chip_offsets]
            )
            self.assertLess(
                np.max(abs(model.fields(x)[0] / true.fields(x)[0] - 1)), 0.02
            )
            for chip in range(3):
                centers = np.linspace(40, 470, 8)
                expected = true.native_profiles(centers, np.arange(-12, 13), chip)
                actual = model.native_profiles(centers, np.arange(-12, 13), chip)
                self.assertLess(
                    np.max(abs(actual - expected) / expected.max(axis=1)[:, None]),
                    0.015,
                )
            self.assertTrue(model.diagnostics["validation"])
            self.assertTrue(model.diagnostics["fpi_validation"])
            self.assertIs(type(model), NativePixelLSF)
            self.assertGreater(info["training_fpi"], 20)
            cal = NativeLSFCalibration({22: model})
            path = Path(directory) / "joint.fits"
            fits.HDUList([fits.PrimaryHDU(), cal.global_hdu()]).writeto(path)
            read = NativeLSFCalibration.read(path)
            np.testing.assert_array_equal(
                read.model(22).parameters(0), model.parameters(0)
            )
            self.assertTrue(read.global_hdu().header["JNTFPI"])

    def test_fpi_only_fit_with_fixed_etalon_width(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            options = dict(
                fiber=22,
                fpi_catalog=fc,
                fpi_peak_table=peaks,
                degree=1,
                horder=5,
                max_fpi_lines_per_chip=12,
                max_nfev=160,
            )
            model, lines, _ = fit_fpi_native(
                fpi,
                etalon_fwhm_kms=1.3,
                validation_sky_files=sky,
                line_catalog=sc,
                **options,
            )
            info = model.diagnostics["joint_fpi"]
            self.assertTrue(info["quality"].startswith("FPI_ONLY"))
            self.assertEqual(info["training_airglow"], 0)
            self.assertGreater(info["validation_airglow"], 5)
            self.assertFalse(np.any(lines.train & (lines.source == 0)))
            x = np.concatenate(
                [np.linspace(o + 30, o + 480, 12) for o in true.chip_offsets]
            )
            self.assertLess(
                np.max(abs(model.fields(x)[0] / true.fields(x)[0] - 1)), 0.03
            )
            chi2 = [v["reduced_chisq"] for v in model.diagnostics["validation"]]
            self.assertLess(np.median(chi2), 2.0)
            alone, alone_lines, _ = fit_fpi_native(fpi, etalon_fwhm_kms=1.3, **options)
            self.assertEqual(alone.diagnostics["joint_fpi"]["airglow_role"], "none")
            self.assertFalse(np.any(alone_lines.source == 0))
            np.testing.assert_allclose(
                alone.fields(x)[0], model.fields(x)[0], rtol=1e-6
            )
            with self.assertRaises(ValueError):
                fit_joint_native(
                    sky, fpi, line_catalog=sc, airglow_role="validate", **options
                )

    def test_fpi_width_update_recovers_width_and_keeps_shape(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            # A reference that is 6% too narrow, with a slope across the detector.
            reference = scaled_width_lsf(true, [0.94, 0.02])
            x = np.concatenate(
                [np.linspace(o + 30, o + 480, 12) for o in true.chip_offsets]
            )
            self.assertGreater(
                np.max(abs(reference.fields(x)[0] / true.fields(x)[0] - 1)), 0.04
            )
            updated, lines = fit_fpi_width_update(
                reference,
                fpi,
                etalon_fwhm_kms=1.3,
                fiber=22,
                fpi_catalog=fc,
                fpi_peak_table=peaks,
                scale_degree=1,
                scale_mode="global",
                validation_sky_files=sky,
                line_catalog=sc,
            )
            self.assertIs(type(updated), NativePixelLSF)
            self.assertLess(
                np.max(abs(updated.fields(x)[0] / true.fields(x)[0] - 1)), 0.01
            )
            # Shape terms (Hermite, wing fraction) are the reference's.
            np.testing.assert_allclose(
                updated.fields(x)[1:-1], reference.fields(x)[1:-1], atol=1e-12
            )
            info = updated.diagnostics["fpi_width_update"]
            self.assertAlmostEqual(info["scale_median"], 1 / 0.94, delta=0.02)
            new = np.median([v["reduced_chisq"] for v in updated.diagnostics["validation"]])
            old = np.median(
                [v["reduced_chisq"] for v in updated.diagnostics["validation_reference"]]
            )
            self.assertLess(new, old)
            path = Path(directory) / "updated.npz"
            updated.save(path)
            np.testing.assert_allclose(
                NativePixelLSF.read(path).fields(x), updated.fields(x)
            )
            # Default form: additive constant per chip; keeps the exported orders.
            flat = scaled_width_lsf(true, [0.94])
            default, _ = fit_fpi_width_update(
                flat, fpi, etalon_fwhm_kms=1.3, fiber=22, fpi_catalog=fc, fpi_peak_table=peaks
            )
            self.assertIs(type(default), ChipAdjustedLSF)
            self.assertEqual(default.diagnostics["fpi_width_update"]["scale_mode"], "chip_additive")
            self.assertLess(
                np.max(abs(default.fields(x)[0] / true.fields(x)[0] - 1)), 0.01
            )
            for k in range(3):
                self.assertEqual(len(default.parameters(k)), len(flat.parameters(k)))
            path = Path(directory) / "default.npz"
            default.save(path)
            back = ChipScaledLSF.read(path)
            self.assertIs(type(back), ChipAdjustedLSF)
            np.testing.assert_allclose(back.fields(x), default.fields(x))
            for k in range(3):
                np.testing.assert_allclose(back.parameters(k), default.parameters(k))

    def test_width_scale_from_airglow_lines(self):
        from apogee_drp.utils.calibration_lsf import load_calibration_windows
        from apogee_drp.utils.pixel_lsf import pixel_line_windows

        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            reference = scaled_width_lsf(true, [0.94])
            lines = load_calibration_windows(
                sky, None, fiber=22, line_catalog=sc, halfwidth=16, min_lines_per_chip=0
            )
            lines, _, _ = pixel_line_windows(
                lines, sky, 22, chip_offsets=true.chip_offsets
            )
            lines.train = np.ones_like(lines.train)
            updated, info, _ = fit_width_scale(reference, lines, scale_degree=0)
            self.assertAlmostEqual(info["scale_median"], 1 / 0.94, delta=0.01)
            self.assertEqual(len(info["chip_scales"]), 3)
            with self.assertRaises(TypeError):
                fit_width_scale(reference, lines, intrinsic_profile="lorentzian")
            chip, cinfo, _ = fit_width_scale(
                reference, lines, scale_degree=0, scale_mode="chip"
            )
            np.testing.assert_allclose(cinfo["chip_scales"], 1 / 0.94, atol=0.015)
            self.assertEqual(np.shape(cinfo["scale_coefficients"]), (3, 1))
            # Each chip exports exactly as the reference scaled by its own factor.
            for k in range(3):
                single = scaled_width_lsf(reference, cinfo["scale_coefficients"][k])
                np.testing.assert_allclose(chip.parameters(k), single.parameters(k))
            add, ainfo, _ = fit_width_scale(
                reference, lines, scale_degree=1, scale_mode="chip_additive"
            )
            np.testing.assert_allclose(ainfo["chip_scales"], 1 / 0.94, atol=0.015)
            self.assertEqual(np.shape(ainfo["scale_coefficients"]), (3, 2))
            for k in range(3):
                # Additive update keeps the exported polynomial orders.
                self.assertEqual(len(add.parameters(k)), len(reference.parameters(k)))
            x = true.chip_offsets + (true.npix - 1) / 2
            np.testing.assert_allclose(
                chip.fields(x)[0],
                [scaled_width_lsf(reference, cinfo["scale_coefficients"][k]).fields(x[k:k + 1])[0, 0]
                 for k in range(3)],
            )

    def test_arc_width_update(self):
        from apogee_drp.utils.arc_lsf import fit_arc_width_update

        with TemporaryDirectory() as directory:
            centers = np.linspace(40, 470, 9) + 0.21
            true, sky, fpi, sc, fc, peaks = synthetic_files(
                Path(directory), sky_centers=centers
            )
            arc = Table()
            arc["WAVE"] = sc["WAVE"]
            arc["NAME"] = ["UI" if i % 5 else "NeI" for i in range(len(sc))]
            arc["FLUX"] = 1000.0
            arc["USEWAVE"] = 1
            reference = scaled_width_lsf(true, [0.95])
            updated, lines = fit_arc_width_update(
                reference,
                [sky],
                fiber=22,
                scale_degree=0,
                lamps=["UNE"],
                catalogs={"UNE": arc},
                species=("U", "Th"),
            )
            info = updated.diagnostics["arc_width_update"]
            self.assertAlmostEqual(info["scale_median"], 1 / 0.95, delta=0.01)
            self.assertEqual(info["lamps"], ["UNE"])
            # Ne lines are excluded when only U/Th are requested.
            self.assertEqual(len(lines.centers), len(sc) - len(range(0, len(sc), 5)))
            new = np.median([v["reduced_chisq"] for v in updated.diagnostics["arc_validation"]])
            old = np.median(
                [v["reduced_chisq"] for v in updated.diagnostics["arc_validation_reference"]]
            )
            self.assertLess(new, old)

    def test_gaussian_and_fixed_source_width_options(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(
                Path(directory), kind="gaussian"
            )
            options = dict(
                fiber=22,
                line_catalog=sc,
                fpi_catalog=fc,
                fpi_peak_table=peaks,
                degree=1,
                horder=5,
                max_fpi_lines_per_chip=12,
                max_nfev=160,
                intrinsic_profile="gaussian",
            )
            model, lines, evaluator = fit_joint_native(
                sky, fpi, intrinsic_prior=(1.3, 0.8), **options
            )
            self.assertAlmostEqual(
                model.diagnostics["joint_fpi"]["fwhm_kms_at_reference"], 1.3, delta=0.25
            )
            fixed, _, _ = fit_joint_native(
                sky, fpi, fit_intrinsic=False, intrinsic_fwhm_kms=1.3, **options
            )
            self.assertFalse(fixed.diagnostics["joint_fpi"]["fitted"])
            self.assertIsNone(fixed.diagnostics["joint_fpi"]["fwhm_error_kms"])
            # Neither serialized instrument vector includes a source-width field.
            self.assertEqual(len(fixed.parameters(0)), len(model.parameters(0)))

    def test_class_entry_and_export_preserve_source_diagnostics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            true, sky, fpi, sc, fc, peaks = synthetic_files(root)
            cal = NativeLSFCalibration.fit(
                sky,
                fibers=[22],
                line_catalog=sc,
                fpi_files=fpi,
                fpi_catalog=fc,
                degree=1,
                horder=5,
                fill_missing=False,
                on_error="raise",
                fpi_options=dict(
                    fpi_peak_table=peaks, max_fpi_lines_per_chip=12, max_nfev=160
                ),
            )
            targets = [root / f"apLSF-{chip}.fits" for chip in "abc"]
            global_file = root / "apLSF.fits"
            cal.write(sky, targets, global_output=global_file)
            with fits.open(global_file) as h:
                self.assertTrue(h["GLOBAL_LSF"].header["JNTFPI"])
                r = h["FIBER_STATUS"].data[21]
                self.assertGreater(r["FPI_FWHM"], 0)
                self.assertEqual(r["FPIQUAL"], "OK")
            read = NativeLSFCalibration.read(global_file)
            self.assertIn("joint_fpi", read.model(22).diagnostics)
            from apogee_drp.utils.native_lsf import visit_global_lsf_hdu

            missing = visit_global_lsf_hdu(targets, 23)
            self.assertEqual(missing.header["LSFSTAT"], "NO_LSF")
            self.assertFalse(missing.header["JNTFPI"])
            diagnostic = cal.plot_diagnostics(root / "overview.pdf")
            self.assertTrue(diagnostic.read_bytes().startswith(b"%PDF"))

    def test_missing_fpi_data_falls_back_to_measured_sky(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(
                Path(directory), sky_centers=np.linspace(45, 470, 6) + 0.13
            )
            for path in fpi:
                with fits.open(path, mode="update") as h:
                    h[1].data[:] = 0
            options = dict(
                fibers=[22],
                line_catalog=sc,
                fpi_files=fpi,
                fpi_catalog=fc,
                degree=1,
                horder=5,
                fill_missing=False,
                on_error="raise",
                fpi_options=dict(fpi_peak_table=peaks),
            )
            cal = NativeLSFCalibration.fit(sky, **options)
            self.assertIn("joint_fpi_fallback", cal.model(22).diagnostics)
            self.assertNotIn("joint_fpi", cal.model(22).diagnostics)
            from unittest.mock import patch

            with patch(
                "apogee_drp.utils.joint_lsf.fit_joint_native",
                side_effect=RuntimeError("joint optimizer failed"),
            ):
                fallback = NativeLSFCalibration.fit(sky, **options)
            self.assertIn(
                "optimizer failed", fallback.model(22).diagnostics["joint_fpi_fallback"]
            )
            with self.assertRaises(RuntimeError):
                NativeLSFCalibration.fit(sky, fpi_fallback="raise", **options)

    def test_detection_does_not_require_exact_absolute_fpi_wavelengths(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            fc["WAVE"] += 7.5  # intentionally far beyond the narrow matching radius
            lines, n = load_fpi_windows(
                fpi,
                fiber=22,
                chip_offsets=true.chip_offsets,
                catalog=fc,
                max_lines_per_chip=8,
            )
            self.assertEqual(len(lines.centers), 24)
            self.assertEqual(
                lines.provenance["peak_initialization"], "data-driven peaks"
            )

    def test_masked_fpi_pixels_do_not_poison_the_projected_fit(self):
        from apogee_drp.utils.calibration_lsf import project_lines

        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            with fits.open(fpi[0], mode="update") as h:
                h[1].data[278, 32] = np.nan
                h[2].data[278, 32] = 0
                h[3].data[278, 32] = 1
            lines, n = load_fpi_windows(
                fpi,
                fiber=22,
                chip_offsets=true.chip_offsets,
                catalog=fc,
                peak_table=peaks,
                max_lines_per_chip=8,
            )
            self.assertTrue(np.isfinite(lines.flux).all())
            evaluator = JointProfile(
                true.coefficients,
                true.origin,
                true.scale,
                5,
                {},
                true.chip_offsets,
                true.npix,
            )
            residual, _, _ = project_lines(
                evaluator.profile(lines, np.zeros(len(lines.centers))), lines
            )
            self.assertTrue(np.isfinite(residual).all())

    def test_raw_fpi_and_time_mismatch_are_explicit(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            for path in fpi:
                with fits.open(path) as h:
                    out = fits.HDUList([x.copy() for x in h[:4]])
                out.writeto(path, overwrite=True)
            windows, n = load_fpi_windows(
                fpi,
                fiber=22,
                chip_offsets=true.chip_offsets,
                catalog=fc,
                peak_table=peaks,
                max_lines_per_chip=8,
            )
            self.assertEqual(len(windows.centers), 24)
            self.assertTrue(
                all(
                    "proxy" in x["wavelength_source"]
                    for x in windows.provenance["fpi_files"]
                )
            )
            with fits.open(fpi[0], mode="update") as h:
                h[0].header["DATE-OBS"] = "2025-01-01T00:00:00"
            with self.assertRaisesRegex(ValueError, "dates differ"):
                fit_joint_native(
                    sky, fpi, line_catalog=sc, fpi_catalog=fc, fpi_peak_table=peaks
                )


class TestFieldTolerance(unittest.TestCase):
    def test_numerical_excursions_are_flagged_but_large_or_invalid_fields_fail(self):
        from apogee_drp.utils.joint_lsf import _check_instrument_fields

        fields = np.array(
            [
                [1.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [-0.0033, 0.40065],
                [2.0, 2.0],
            ]
        )
        original = fields.copy()
        result = _check_instrument_fields(fields)
        self.assertTrue(result["near_boundary"])
        np.testing.assert_array_equal(fields, original)
        with self.assertRaises(RuntimeError):
            _check_instrument_fields(fields, 1e-4)
        for row, value in [(4, -0.006), (4, 0.406), (0, 0.0), (5, 0.9), (0, np.nan)]:
            bad = fields.copy()
            bad[row, 0] = value
            with self.assertRaises(RuntimeError):
                _check_instrument_fields(bad)
        for tolerance in [-1, np.nan, 0.02]:
            with self.assertRaises(ValueError):
                _check_instrument_fields(fields, tolerance)
        fields[4] = [0.01, 0.39]
        self.assertFalse(_check_instrument_fields(fields)["near_boundary"])

    def test_wing_width_may_touch_core_width_within_tolerance(self):
        # Real fits put the wing width ~0.001 px below the core width near the
        # chip ends; the profile is unchanged there, so flag, don't reject.
        from apogee_drp.utils.joint_lsf import _check_instrument_fields

        fields = np.array(
            [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.2, 0.2], [2.0, 0.9987]]
        )
        result = _check_instrument_fields(fields)
        self.assertTrue(result["near_boundary"])
        self.assertAlmostEqual(result["width_order_min"], -0.0013)
        fields[5, 1] = 0.98
        with self.assertRaises(RuntimeError):
            _check_instrument_fields(fields)


class ParallelFiberFitTests(unittest.TestCase):
    """NativeLSFCalibration.fit(nproc=N) must give exactly the serial result."""

    def _assert_same(self, a, b):
        self.assertEqual(a.status, b.status)
        self.assertEqual(list(a.models), list(b.models))
        for fiber in a.models:
            np.testing.assert_array_equal(
                a.models[fiber].coefficients, b.models[fiber].coefficients
            )
            for chip in range(3):
                np.testing.assert_array_equal(
                    a.models[fiber].parameters(chip), b.models[fiber].parameters(chip)
                )

    def test_parallel_airglow_fit_matches_serial(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(
                Path(directory), sky_centers=np.arange(25.3, 495, 31.1)
            )
            kw = dict(line_catalog=sc, fibers=[21, 22, 23], degree=1, horder=5,
                      fill_missing=False)
            serial = NativeLSFCalibration.fit(sky, nproc=1, **kw)
            parallel = NativeLSFCalibration.fit(sky, nproc=3, **kw)
        self.assertEqual(serial.status[22], "OK")
        self.assertNotEqual(serial.status[21], "OK")
        self._assert_same(serial, parallel)

    def test_parallel_joint_fit_matches_serial(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            kw = dict(line_catalog=sc, fibers=[21, 22], degree=1, horder=5,
                      fill_missing=False, fpi_files=fpi, fpi_catalog=fc,
                      fpi_options=dict(fpi_peak_table=peaks,
                                       max_fpi_lines_per_chip=12, max_nfev=160))
            serial = NativeLSFCalibration.fit(sky, nproc=1, **kw)
            parallel = NativeLSFCalibration.fit(sky, nproc=2, **kw)
        self.assertEqual(serial.status[22], "OK")
        self._assert_same(serial, parallel)

    def test_parallel_raise_names_the_failed_fiber(self):
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "Native LSF fiber 21"):
                NativeLSFCalibration.fit(sky, line_catalog=sc, fibers=[21, 22],
                                         degree=1, horder=5, fill_missing=False,
                                         on_error="raise", nproc=2)
            with self.assertRaises(ValueError):
                NativeLSFCalibration.fit(sky, line_catalog=sc, fibers=[22], nproc=0)


class WidthOutlierTests(unittest.TestCase):
    """reject_width_outliers removes a fiber much broader than its neighbors."""

    def test_broad_fiber_is_rejected_and_filled(self):
        from dataclasses import replace
        with TemporaryDirectory() as directory:
            true, sky, fpi, sc, fc, peaks = synthetic_files(
                Path(directory), sky_centers=np.arange(25.3, 495, 31.1)
            )
            fit = NativeLSFCalibration.fit(
                sky, line_catalog=sc, fibers=[22], degree=1, horder=5,
                fill_missing=False,
            )
            base = fit.models[22]
            models = {}
            for f in range(10, 21):
                c = base.coefficients.copy()
                c[0, 0] *= 1 + 0.002 * (f - 15)   # small, smooth variation
                models[f] = replace(base, coefficients=c,
                                    diagnostics=dict(base.diagnostics))
            broad = models[15].coefficients.copy()
            broad[0] *= 1.5
            broad[-1] *= 1.5
            models[15] = replace(models[15], coefficients=broad)
            cal = NativeLSFCalibration(models, {f: "OK" for f in models}, {})
            rejected = cal.reject_width_outliers(0.25, neighbors=3)
            self.assertEqual(rejected, [15])
            self.assertTrue(cal.status[15].startswith("WIDTH_OUTLIER"))
            self.assertNotIn(15, cal.models)
            self.assertIn(15, cal.provenance["width_outliers"]["rejected"])
            cal.fill_missing([15], neighbors=3, check_peaks=False)
            self.assertTrue(cal.status[15].startswith("FILLED_"))
            # Filled from the neighbors: close to the unperturbed width.
            np.testing.assert_allclose(
                cal.models[15].coefficients[0, 0], base.coefficients[0, 0],
                rtol=0.03)
            # A 5% excursion is kept
            cal2 = NativeLSFCalibration(dict(models), {f: "OK" for f in models}, {})
            mild = models[15].coefficients.copy() / 1.5 * 1.05
            cal2.models[15] = replace(models[15], coefficients=mild)
            self.assertEqual(cal2.reject_width_outliers(0.25, neighbors=3), [])


def test_width_scale_passes_fixed_wing_to_the_field_check(monkeypatch, tmp_path):
    # A measured (fixed) wing may be narrower than the core (APO chip c:
    # Lorentzian HWHM 0.88 px); DailyLSF's width update must not reject it.
    from apogee_drp.utils import joint_lsf
    from apogee_drp.utils.calibration_lsf import load_calibration_windows
    from apogee_drp.utils.pixel_lsf import pixel_line_windows

    true, sky, fpi, sc, fc, peaks = synthetic_files(tmp_path)
    reference = scaled_width_lsf(true, [0.94])
    lines = load_calibration_windows(
        sky, None, fiber=22, line_catalog=sc, halfwidth=16, min_lines_per_chip=0
    )
    lines, _, _ = pixel_line_windows(lines, sky, 22, chip_offsets=true.chip_offsets)
    lines.train = np.ones_like(lines.train)
    seen = []
    original = joint_lsf._check_instrument_fields

    def spy(physical, tolerance=0.005, *args, **kwargs):
        seen.append(kwargs.get("fixed_wing", False))
        return original(physical, tolerance, *args, **kwargs)

    monkeypatch.setattr(joint_lsf, "_check_instrument_fields", spy)
    joint_lsf.fit_width_scale(reference, lines, scale_degree=0)
    reference.fixed_wing = np.array([[0.08, 1.5], [0.10, 1.6], [0.07, 0.88]])
    joint_lsf.fit_width_scale(reference, lines, scale_degree=0)
    assert seen == [False, True]
