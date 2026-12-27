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
    def _check_builder(self, fpiid=None, shared=False, fiber_major=False):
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
                cmjd=lambda frame: "59000",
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
                    [1, 2], 123, psfid=456, fibers=[22], fpiid=fpiid, fpi_shared=shared
                )
            self.assertIs(result, cal)
            # The fourth registered product is apLSF-ID-diagnostics.fits; its
            # plots go next to it as apLSF-ID-diagnostics.pdf.
            self.assertEqual(seen["diagnostic_output"], outputs[3].with_suffix(".pdf"))
            self.assertEqual(seen["fit_options"]["fpi_shared"], shared)
            self.assertEqual(seen["fit_options"]["horder"], 5)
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
