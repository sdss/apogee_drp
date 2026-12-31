"""Exercise the production builder without site database/raw-ramp dependencies."""

import ast
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
from astropy.io import fits
from apogee_drp.utils.native_lsf import NativeLSFCalibration


class GlobalBuilderTests(unittest.TestCase):
    def _check_builder(self, fpiid=None, shared=False, fiber_major=False, wing=None,
                       mjd="59000", filled=()):
        # Execute the real builder source, substituting only the site loader,
        # raw-exposure preparation and product lock. Numerical modules are real.
        path = Path(__file__).parents[1] / "python/apogee_drp/apred/cal/lsf.py"
        tree = ast.parse(path.read_text())
        tree.body = [
            node
            for node in tree.body
            if not (
                isinstance(node, ast.ImportFrom)
                and node.module in ("utils", "apload")
                or isinstance(node, ast.ImportFrom)
                and any(a.name == "apload" for a in node.names)
            )
        ]
        namespace = {
            "__name__": "apogee_drp.apred.cal.lsf",
            "__package__": "apogee_drp.apred.cal",
        }
        exec(compile(tree, str(path), "exec"), namespace)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            outputs = [root / f"LSF-{c}.fits" for c in "abcd"]
            # The builder takes the wavelengths of the first exposure's ap1D
            # (after the sky-line correction): HDU4 wavelength, HDU5 coefficients.
            wavefiles = []
            for i, c in enumerate("abc"):
                p = root / f"ap1D-{c}-1.fits"
                wavefiles.append(str(p))
                fits.HDUList(
                    [
                        fits.PrimaryHDU(),
                        fits.ImageHDU(np.ones((300, 64))),
                        fits.ImageHDU(np.ones((300, 64))),
                        fits.ImageHDU(np.zeros((300, 64), dtype=np.int16)),
                        fits.ImageHDU(np.ones((300, 64)) * (15500 + i * 500)),
                        fits.ImageHDU(np.zeros((300, 14))),
                    ]
                ).writeto(p)

            # The loader may return [pixel, fiber] or, as apload does at
            # Utah, [fiber, pixel]; the builder must accept both.
            shape = (300, 64) if fiber_major else (64, 300)

            def spectrum(frame):
                return {
                    c: dict(
                        header=fits.Header({"DITHPIX": 0.5}),
                        flux=np.ones(shape) * frame,
                        err=np.ones(shape) * 2,
                        mask=np.zeros(shape, int),
                    )
                    for c in "abc"
                }

            load = SimpleNamespace(
                spectrum=spectrum,
                filename=lambda kind, *a, **k: (str(root / "ap1D-1.fits")
                                                if kind == "1D" else wavefiles),
                cmjd=lambda frame: mjd,
                product_exists=lambda *a: all(p.exists() for p in outputs),
            )

            @contextmanager
            def product_lock(*args, **kwargs):
                yield True, list(map(str, outputs))

            namespace["apload"] = SimpleNamespace(ApLoad=lambda **kwargs: load)
            namespace["product_build_lock"] = product_lock
            seen = {}

            class Calibration:
                provenance = {}
                filled_fibers = list(filled)

                def write(self, inputs, chip_outputs, **kwargs):
                    seen["outputs"] = chip_outputs
                    seen["write_options"] = kwargs
                    for path in inputs:
                        with fits.open(path) as h:
                            np.testing.assert_array_equal(h[1].data, 3.0)
                            np.testing.assert_allclose(h[2].data, np.sqrt(8.0))
                            self.assert_equal_shape(h[4].data.shape)
                    for p in outputs:
                        fits.PrimaryHDU().writeto(p)

                def plot_diagnostics(self, output):
                    seen["diagnostic_output"] = output

                @staticmethod
                def assert_equal_shape(shape):
                    assert shape == (300, 64)

            cal = Calibration()
            fake_wing = np.array([[0.07, 1.3], [0.08, 1.6], [0.09, 1.1]])

            class FakeWing:
                wing = fake_wing

                @staticmethod
                def header_cards():
                    return {"WINGF_A": 0.07}

                @staticmethod
                def hdu():
                    return fits.BinTableHDU(name="WING")

                @staticmethod
                def summary():
                    return {"wing": fake_wing.tolist()}

            def measure(load_, frames, arcs, nights, table, **kwargs):
                seen["measure"] = dict(frames=frames, arcs=arcs, nights=nights,
                                       table=np.array(table), **kwargs)
                return FakeWing()

            namespace["_measure_era_wing"] = measure

            def fit(inputs, **kwargs):
                seen["fit_options"] = kwargs
                if fpiid is not None:
                    assert len(kwargs["fpi_files"]) == 3
                    for path in kwargs["fpi_files"]:
                        with fits.open(path) as h:
                            np.testing.assert_array_equal(h[1].data, 3.0)
                            assert h[1].data.shape == (300, 64)
                            assert h[4].data.shape == (300, 64)
                            assert h[5].data.shape == (300, 14)
                return cal

            process = SimpleNamespace(
                process=lambda *a, **kwargs: seen.update(process3d_options=kwargs)
            )

            class Files(list):
                """The a, b, c files of one exposure (the first's are the
                ap1D files with wavelengths written above)."""

            class Builder:
                """The extraction with wavelengths into the work directory."""
                def __init__(self, *args, **kwargs):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    return False
                def process3d(self, nums, **kwargs):
                    # 3D afresh into the work directory
                    seen.setdefault("process3d_calls", []).append((list(nums), kwargs))
                def private(self, nums, **kwargs):
                    seen.update(process_options=kwargs)
                    out = {}
                    for n in nums:
                        out[int(n)] = Files(wavefiles)
                        out[int(n)].frame = int(n)
                    return out

            from apogee_drp.apred.cal import extraction
            with patch.dict(
                sys.modules, {"apogee_drp.apred.process": process}
            ), patch.object(NativeLSFCalibration, "fit", side_effect=fit), \
                 patch.object(extraction, "BuilderSpectra", Builder), \
                 patch.object(extraction, "read_spectrum",
                              lambda files: spectrum(files.frame)):
                result = namespace["build_lsf"](
                    [1, 2], 123, psfid=456, fibers=[22], fpiid=fpiid, fpi_shared=shared,
                    wing=wing, wing_arcs=[7, 8] if wing == "measure" else None,
                )
            self.seen = seen
            self.assertIs(result, cal)
            # The fourth registered product is apLSF-ID-diagnostics.fits; its
            # plots go next to it as apLSF-ID-diagnostics.pdf.
            self.assertEqual(seen["diagnostic_output"], outputs[3].with_suffix(".pdf"))
            self.assertEqual(seen["fit_options"]["fpi_shared"], shared)
            self.assertEqual(seen["fit_options"]["horder"], 6)
            self.assertEqual(seen["fit_options"]["degree"], 3)
            self.assertEqual(seen["fit_options"]["min_snr"], 15.0)
            self.assertEqual(seen["fit_options"]["fibers"], [22])
            self.assertEqual(seen["write_options"]["global_output"], str(outputs[3]))
            self.assertEqual(seen["process_options"]["waveid"], 123)
            self.assertEqual(cal.provenance["exposures"], [1, 2])
            if fpiid is not None:
                self.assertEqual(cal.provenance["fpi_exposures"], fpiid)
                self.assertFalse(seen["process_options"]["skywave"])
                self.assertEqual(
                    seen["fit_options"]["fpi_options"]["observatory"], "apo"
                )

    def test_default_builder_prepares_joint_native_inputs_and_full_products(self):
        self._check_builder()
        self.assertNotIn("fixed_wing", self.seen["fit_options"]["fpi_options"])
        self.assertNotIn("header_cards", self.seen["write_options"])

    def test_mostly_filled_build_warns(self):
        with self.assertWarnsRegex(UserWarning, "only 0 of 1 fibers were fitted.*makecal --lsffpi"):
            self._check_builder(filled=[22])
        with self.assertWarnsRegex(UserWarning, "only 0 of 1 fibers were fitted") as caught:
            self._check_builder(fpiid=[3], filled=[22])  # an FPI exposure was used
        self.assertNotIn("lsffpi", str(caught.warning))

    def test_table_wing_holds_the_era_values(self):
        self._check_builder(wing="table", mjd="61000")
        options = self.seen["fit_options"]["fpi_options"]
        np.testing.assert_allclose(options["fixed_wing"],
                                   [[0.075, 1.3], [0.09, 1.67], [0.09, 1.07]])
        self.assertEqual(options["wing_type"], 2)
        self.assertTrue(options["centred"])
        self.assertTrue(str(self.seen["fit_options"]["line_catalog"]).endswith(
            "airglow_lsf_clean.txt"))

    def test_measured_wing_is_held_and_written(self):
        self._check_builder(wing="measure", mjd="61000")
        measure = self.seen["measure"]
        self.assertEqual(measure["frames"], [1, 2])
        self.assertEqual(measure["arcs"], [7, 8])
        np.testing.assert_allclose(measure["table"][0], [0.075, 1.3])
        self.assertEqual(measure["observatory"], "apo")
        self.assertEqual(measure["calibration_ids"]["psfid"], 456)
        options = self.seen["fit_options"]["fpi_options"]
        np.testing.assert_allclose(options["fixed_wing"][2], [0.09, 1.1])
        self.assertEqual(options["wing_type"], 2)
        self.assertEqual(self.seen["write_options"]["header_cards"], {"WINGF_A": 0.07})
        self.assertEqual(self.seen["write_options"]["extra_hdus"][0].name, "WING")

    def test_measured_wing_needs_arcs(self):
        with self.assertRaisesRegex(ValueError, "wing_arcs"):
            self._check_builder_wing_without_arcs()

    def _check_builder_wing_without_arcs(self):
        path = Path(__file__).parents[1] / "python/apogee_drp/apred/cal/lsf.py"
        namespace = {"__name__": "apogee_drp.apred.cal.lsf",
                     "__package__": "apogee_drp.apred.cal"}
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if not (
            isinstance(n, ast.ImportFrom) and (n.module in ("utils", "apload")
                                               or any(a.name == "apload" for a in n.names)))]
        exec(compile(tree, str(path), "exec"), namespace)
        namespace["build_lsf"]([1], 123, psfid=456, wing="measure")

    def test_builder_processes_fpi_exposures_and_supplies_native_data(self):
        self._check_builder(fpiid=[3])

    def test_builder_accepts_fiber_major_spectra_for_sky_and_fpi(self):
        # apload.spectrum returns [fiber, pixel] (300, 2048) arrays.
        self._check_builder(fpiid=[3], fiber_major=True)

    def test_builder_forwards_shared_source_option(self):
        self._check_builder(fpiid=[3], shared=True)

    def test_shared_builder_rejects_averaging_separate_fpi_exposures(self):
        with self.assertRaisesRegex(ValueError, "one FPI exposure"):
            self._check_builder(fpiid=[3, 4], shared=True)


if __name__ == "__main__":
    unittest.main()
