"""Source sharing must not masquerade as a common pixel position or LSF width."""
import unittest
from copy import deepcopy
import numpy as np
from apogee_drp.utils.ensemble_lsf import EnsembleProblem, FiberBlock, inverse_wave
from apogee_drp.utils.joint_lsf import JointLines, JointProfile, CSPEED
from apogee_drp.utils.pixel_lsf import NativePixelLSF


def synthetic_problem(noise=1.0, kind="lorentzian"):
    rng = np.random.default_rng(612)
    blocks = []
    npix = 300
    offsets = np.array([-600.0, 0.0, 600.0])
    keys = [f"{c}:{j}" for c in range(3) for j in range(12)]
    base = np.array(
        [
            17000 - 1000 * c - 0.35 * x
            for c in range(3)
            for x in np.linspace(28, 270, 12)
        ]
    )
    for fiber, sigma, zero in [(22, 0.9, 0.0), (100, 1.1, 0.15), (250, 1.3, -0.2)]:
        waves = [17000 - 1000 * c - 0.35 * (np.arange(npix) + zero) for c in range(3)]
        sky = np.array([38, 90, 148, 210, 260])
        centers = []
        chips = []
        source = []
        line_keys = []
        for c in range(3):
            centers.extend(sky + offsets[c])
            chips.extend([c] * len(sky))
            source.extend([0] * len(sky))
            line_keys.extend([None] * len(sky))
            pixel, _ = inverse_wave(base[c * 12 : (c + 1) * 12], waves[c])
            centers.extend(pixel + offsets[c])
            chips.extend([c] * 12)
            source.extend([1] * 12)
            line_keys.extend(keys[c * 12 : (c + 1) * 12])
        centers = np.array(centers)
        chips = np.array(chips)
        source = np.array(source)
        n = len(centers)
        absolute = np.round(centers[:, None] + np.arange(-10, 11))
        co = np.zeros((4, 2))
        co[:, 0] = [sigma, 0.015, 0.035, 3.5]
        co[0, 1] = 0.025
        model = NativePixelLSF(co, 150.0, 900.0, 3, {}, offsets, npix)
        ratio = np.zeros((n, 5))
        ratio[:, 0] = 1.0
        lines = JointLines(
            lo=absolute - 0.5,
            hi=absolute + 0.5,
            flux=np.zeros_like(absolute),
            error=np.full_like(absolute, noise),
            valid=np.ones_like(absolute, bool),
            centers=centers,
            separation=np.zeros(n),
            chip=chips,
            ids=np.arange(n),
            train=np.ones(n, bool),
            x=absolute - centers[:, None],
            provenance={"fiber": fiber},
            source=source,
            intrinsic_scale=np.zeros(n),
            component_offsets=np.zeros((n, 5)),
            component_ratios=ratio,
        )
        # Held-out measurements vary by fiber; every source retains >=2 training fibers.
        fpi = np.flatnonzero(source)
        lines.train[fpi[np.arange(len(fpi)) % 7 == fiber % 7]] = False
        blocks.append(FiberBlock(fiber, lines, model, waves, line_keys))
    problem = EnsembleProblem(
        blocks,
        keys,
        base,
        reference_fiber=22,
        correction_degree=1,
        intrinsic_profile=kind,
        intrinsic_fwhm_kms=1.1,
    )
    truth = problem.initial.copy()
    truth[0] = 1.3
    truth[1 : problem.nglobal] = 0.3 * np.sin(np.arange(len(keys)))
    for layout in problem.layout:
        if layout["nmap"]:
            start = layout["start"] + layout["ncoef"] + len(layout["sky"])
            truth[start : layout["stop"]] = np.tile([0.12, -0.025], 3) * (
                1 if layout["block"].fiber == 100 else -0.7
            )
        full = layout["block"].lines
        shift, *_ = problem.mapping(
            layout, truth, lines=full, keys=layout["block"].keys
        )
        model = layout["evaluator"]
        model.extra = np.array([1.3])
        profile = model.profile(full, shift)
        full.flux[:] = 16000 * profile + 50 + rng.normal(size=profile.shape) * noise
        # Data slices are copies; update their flux after simulation.
        layout["data"].flux[:] = full.flux[full.train]
    return problem, truth


class EnsembleTests(unittest.TestCase):
    def test_inverse_wave_handles_reversed_sampling_and_rejects_extrapolation(self):
        p, d = inverse_wave([12.5, 10.5], [13, 12, 11, 10])
        np.testing.assert_allclose(p, [0.5, 2.5])
        np.testing.assert_allclose(d, -1)
        with self.assertRaises(ValueError):
            inverse_wave([14], [13, 12, 11, 10])
        with self.assertRaises(ValueError):
            inverse_wave([12], [13, 11, 12, 10])

    def test_shared_jacobian_includes_width_wavelength_and_pixel_map_scale(self):
        problem, truth = synthetic_problem()
        r, j = problem.evaluate(truth)
        j = j.toarray()
        columns = [
            0,
            1,
            problem.nglobal,
            problem.layout[-1]["stop"] - 1,
            problem.layout[-1]["stop"] - 2,
        ]
        for column in columns:
            plus = truth.copy()
            minus = truth.copy()
            plus[column] += 1e-5
            minus[column] -= 1e-5
            numeric = (problem.evaluate(plus)[0] - problem.evaluate(minus)[0]) / 2e-5
            np.testing.assert_allclose(
                j[:, column], numeric, rtol=2e-4, atol=1e-4, err_msg=str(column)
            )

    def test_recovers_shared_source_with_distinct_fiber_lsf_and_map_corrections(self):
        problem, truth = synthetic_problem(noise=2.0)
        fit = problem.solve(max_nfev=120)
        self.assertTrue(fit.success, fit.message)
        self.assertAlmostEqual(fit.x[0], 1.3, delta=0.06)
        np.testing.assert_allclose(
            fit.x[1 : problem.nglobal], truth[1 : problem.nglobal], atol=0.025
        )
        for layout in problem.layout:
            self.assertAlmostEqual(
                fit.x[layout["start"]], truth[layout["start"]], delta=0.01
            )
        # FPI line centers are not optimizer variables. Only sky centers are free.
        expected = problem.nglobal + sum(
            x["ncoef"] + len(x["sky"]) + x["nmap"] for x in problem.layout
        )
        self.assertEqual(len(fit.x), expected)
        self.assertLess(np.mean(fit.fun**2), 1.2)

    def test_held_out_flux_does_not_enter_shared_training_likelihood(self):
        problem, truth = synthetic_problem()
        before = problem.evaluate(truth)[0].copy()
        for block in problem.blocks:
            block.lines.flux[~block.lines.train] += 1e6
        problem.cache = {}
        after = problem.evaluate(truth)[0]
        np.testing.assert_array_equal(before, after)

    def test_public_calibration_entry_and_fits_roundtrip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from astropy.io import fits
        from astropy.table import vstack
        from .test_joint_lsf import synthetic_files
        from apogee_drp.utils.native_lsf import NativeLSFCalibration

        with TemporaryDirectory() as directory:
            root = Path(directory)
            true, sky, fpi, sc, fc, peaks = synthetic_files(root, noise=2.0)
            fibers = [22, 100, 250]
            for path in sky + fpi:
                with fits.open(path, mode="update") as hdus:
                    for h in hdus:
                        if h.data is None or h.data.ndim != 2:
                            continue
                        if h.data.shape[0] == 300:
                            for fiber in fibers:
                                h.data[300 - fiber] = h.data[278].copy()
                        elif h.data.shape[1] == 300:
                            for fiber in fibers:
                                h.data[:, 300 - fiber] = h.data[:, 278].copy()
            tables = []
            for fiber in fibers:
                t = peaks.copy()
                t["row"] = 300 - fiber
                tables.append(t)
            peaks = vstack(tables)
            cal = NativeLSFCalibration.fit(
                sky,
                fpi_files=fpi,
                fpi_shared=True,
                fibers=fibers,
                line_catalog=sc,
                fpi_catalog=fc,
                degree=1,
                horder=5,
                fill_missing=False,
                fpi_options=dict(
                    reference_fiber=22,
                    correction_degree=1,
                    max_fpi_lines_per_chip=12,
                    fpi_peak_table=peaks,
                    initial_models={f: true for f in fibers},
                    max_nfev=120,
                ),
            )
            self.assertEqual(len(cal.models), 3)
            shared = cal.provenance["shared_fpi"]
            self.assertAlmostEqual(shared["intrinsic_fwhm_kms"], 1.3, delta=0.1)
            for model in cal.models.values():
                self.assertEqual(
                    model.diagnostics["joint_fpi"]["fwhm_kms_at_reference"],
                    shared["intrinsic_fwhm_kms"],
                )
                self.assertFalse(model.diagnostics["joint_fpi"]["source_centers_free"])
                self.assertIs(type(model), NativePixelLSF)
            path = root / "shared.fits"
            fits.HDUList([fits.PrimaryHDU(), cal.global_hdu()]).writeto(path)
            loaded = NativeLSFCalibration.read(path)
            np.testing.assert_array_equal(
                loaded.model(250).coefficients, cal.model(250).coefficients
            )
            self.assertTrue(
                loaded.model(250).diagnostics["joint_fpi"]["source_wavelengths_shared"]
            )
            output = root / "calibration.fits"
            cal.write(
                sky, [root / f"lsf-{c}.fits" for c in "abc"], global_output=output
            )
            reread = NativeLSFCalibration.read(output)
            self.assertEqual(
                reread.provenance["shared_fpi"]["source_lines"], shared["source_lines"]
            )
            from apogee_drp.utils.ensemble_lsf import validate_shared_calibration

            validation = validate_shared_calibration(
                cal,
                sky,
                fpi,
                fibers=[100],
                line_catalog=sc,
                fpi_catalog=fc,
                fpi_peak_table=peaks,
                max_fpi_lines_per_chip=12,
                workers=1,
            )
            rows = [r for r in validation["rows"] if r["source"] == "fpi"]
            self.assertTrue(rows)
            self.assertTrue(
                all(np.isfinite(r["wavelength_residual_pixels"]) for r in rows)
            )


class BlockSolverTests(unittest.TestCase):
    def test_block_and_sparse_solvers_agree_on_shared_source(self):
        problem, truth = synthetic_problem(noise=2.0)
        block = problem.solve_block(max_nfev=100)
        sparse = problem.solve(max_nfev=100)
        self.assertTrue(block.success, block.message)
        self.assertTrue(sparse.success, sparse.message)
        self.assertAlmostEqual(block.x[0], sparse.x[0], delta=0.002)
        self.assertLess(abs(block.cost - sparse.cost), 0.05)
        covariance = problem.shared_covariance(block.jac)
        self.assertIsNotNone(covariance)
        self.assertGreater(covariance[0, 0], 0)

    def test_prepared_input_identity_and_epoch_are_checked_without_reading_files(self):
        from apogee_drp.utils.ensemble_lsf import fit_shared_native

        sky = ["sky-a", "sky-b", "sky-c"]
        fpi = ["fpi-a", "fpi-b", "fpi-c"]
        provenance = dict(sky_files=sky, fpi_files=fpi, time_separation_days=5.0)
        prepared = ([], [], [], {22: "PREPARED", 100: "PREPARED"}, provenance)
        with self.assertRaisesRegex(ValueError, "contemporaneous"):
            fit_shared_native(sky, fpi, fibers=[22, 100], prepared=prepared)
        provenance["time_separation_days"] = 0.3
        provenance["sky_files"] = ["other-a", "other-b", "other-c"]
        with self.assertRaisesRegex(ValueError, "match requested"):
            fit_shared_native(sky, fpi, fibers=[22, 100], prepared=prepared)

    def test_incomplete_checkpoint_resumes_and_rejects_changed_data(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        problem, truth = synthetic_problem(noise=2.0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "optimizer-checkpoint.npz"
            first = problem.solve_block(max_nfev=3, checkpoint_file=path)
            self.assertFalse(first.success)
            self.assertTrue(path.exists())
            resumed = problem.solve_block(max_nfev=100, checkpoint_file=path)
            self.assertTrue(resumed.success, resumed.message)
            self.assertAlmostEqual(resumed.x[0], 1.3, delta=0.06)
            again = problem.solve_block(max_nfev=2, checkpoint_file=path)
            self.assertTrue(again.success)
            np.testing.assert_array_equal(again.x, resumed.x)
            other, _ = synthetic_problem(noise=3.0)
            with self.assertRaisesRegex(ValueError, "does not match"):
                other.solve_block(checkpoint_file=path)

    def test_block_solver_matches_bounded_reference_when_source_hits_limit(self):
        problem, truth = synthetic_problem(noise=2.0)
        problem.bounds[1][0] = 1.25
        block = problem.solve_block(max_nfev=120)
        reference = problem.solve(max_nfev=160)
        self.assertTrue(block.success, block.message)
        self.assertTrue(reference.success, reference.message)
        self.assertAlmostEqual(block.x[0], 1.25, places=6)
        self.assertLess(abs(block.cost - reference.cost), 0.05)

    def test_parallel_pixel_blocks_reproduce_serial_joint_fit(self):
        problem, truth = synthetic_problem(noise=2.0)
        serial = problem.solve_block(max_nfev=100)
        parallel = problem.solve_block(max_nfev=100, evaluation_workers=2)
        self.assertTrue(parallel.success, parallel.message)
        np.testing.assert_allclose(parallel.x, serial.x, rtol=1e-9, atol=1e-10)
        self.assertAlmostEqual(parallel.cost, serial.cost, places=8)
