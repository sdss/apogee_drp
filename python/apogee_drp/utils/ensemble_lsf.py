"""Fit a common etalon source and fiber-dependent native instrumental LSFs.

Source resonances are identified in wavelength, not by fiber-local peak number.
A sparse pixel likelihood fits one FPI width, one wavelength per resonance,
and separate instrumental polynomials and smooth pixel-map corrections per
fiber. Airglow centers remain independent. Amplitudes/backgrounds are projected
out. No free center is supplied for an individual FPI peak.
"""
from dataclasses import dataclass, field
from pathlib import Path
from copy import deepcopy
import json
import hashlib
import time
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import least_squares, OptimizeResult
from scipy.sparse import csr_matrix, vstack
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from .calibration_lsf import (
    LineWindows,
    load_calibration_windows,
    project_lines,
    evaluate_held_out,
)
from .pixel_lsf import NativePixelLSF, pixel_line_windows
from .joint_lsf import (
    JointLines,
    JointProfile,
    CSPEED,
    load_fpi_windows,
    default_fpi_catalog,
    _unique_sky_pixels,
    _check_instrument_fields,
)


def inverse_wave(wavelength, wave):
    """Piecewise-linear inverse wavelength map and its signed dx/dlambda.

    Extrapolation is forbidden. No spline or common pixel position is assumed.
    """
    wave = np.asarray(wave, float)
    if (
        wave.ndim != 1
        or len(wave) < 2
        or not np.isfinite(wave).all()
        or np.any(wave <= 0)
    ):
        raise ValueError("Invalid wavelength map")
    pixels = np.arange(len(wave), dtype=float)
    if np.all(np.diff(wave) < 0):
        wave, pixels = wave[::-1], pixels[::-1]
    elif not np.all(np.diff(wave) > 0):
        raise ValueError("Wavelength map must be monotonic")
    w = np.asarray(wavelength, float)
    if np.any(w < wave[0]) or np.any(w > wave[-1]):
        raise ValueError("FPI wavelength lies outside detector map")
    i = np.clip(np.searchsorted(wave, w) - 1, 0, len(wave) - 2)
    slope = (pixels[i + 1] - pixels[i]) / (wave[i + 1] - wave[i])
    return pixels[i] + slope * (w - wave[i]), slope


@dataclass
class FiberBlock:
    """Windows and starting instrument for one physical fiber (IDs 1..300)."""

    fiber: int
    lines: JointLines
    model: NativePixelLSF
    waves: list
    keys: list
    velocity_scale: np.ndarray = field(default_factory=lambda: np.array([]))


_EVALUATE_PROBLEM = None
_EVALUATE_LAYOUTS = None


def _initialize_evaluate_worker(problem):
    global _EVALUATE_PROBLEM, _EVALUATE_LAYOUTS
    _EVALUATE_PROBLEM = problem
    _EVALUATE_LAYOUTS = list(problem.layout)
    problem._executor = None


def _evaluate_worker(job):
    index, parameters = job
    _EVALUATE_PROBLEM.layout = [_EVALUATE_LAYOUTS[index]]
    # Each job selects another block, so parameter-only cache hits are invalid.
    return _EVALUATE_PROBLEM.evaluate(parameters, jacobian=False)


class EnsembleProblem:
    """Sparse variable-projection likelihood with exact shared source parameters.

    The first global parameter is FPI FWHM in km/s at the reference wavelength.
    Other globals are logarithmic wavelength offsets in km/s, one per source
    resonance. Each fiber has instrumental coefficients, free *sky* centers,
    and per-chip Chebyshev pixel-map corrections. The reference fiber's map is
    fixed, removing the common wavelength/map gauge. Catalog wavelengths only
    identify resonances and initialize the fit; they are not fixed constraints.
    """

    def __init__(
        self,
        blocks,
        source_keys,
        base_wavelengths,
        *,
        reference_fiber,
        correction_degree=2,
        intrinsic_profile="lorentzian",
        intrinsic_fwhm_kms=1.4,
        intrinsic_bounds=(0.05, 5.0),
        reference_wavelength=16000.0,
        width_law="constant_frequency",
        max_source_velocity=10.0,
        max_map_coefficient=0.8,
        field_penalty_weight=300.0,
        prediction_only=False,
    ):
        self.prediction_only = bool(prediction_only)
        if not np.isfinite(field_penalty_weight) or field_penalty_weight <= 0:
            raise ValueError("field_penalty_weight must be positive")
        # Same default as the per-fiber fit. A 10x stiffer penalty kept
        # wing fractions in range but stopped the block solver converging
        # on real data, so small excursions are instead tolerated and
        # flagged after the fit (fit_shared_native wing_fraction_tolerance).
        self.field_penalty_weight = float(field_penalty_weight)
        if not blocks or (
            not prediction_only
            and (len(blocks) < 2 or reference_fiber not in [b.fiber for b in blocks])
        ):
            raise ValueError(
                "At least two fibers and an included reference fiber required for fitting"
            )
        if correction_degree not in (0, 1, 2, 3):
            raise ValueError("correction_degree must be 0..3")
        if width_law not in (
            "constant_frequency",
            "constant_velocity",
        ) or intrinsic_profile not in ("lorentzian", "gaussian"):
            raise ValueError("Unknown intrinsic width law/profile")
        if (
            not 0 < intrinsic_bounds[0] < intrinsic_bounds[1]
            or not intrinsic_bounds[0] <= intrinsic_fwhm_kms <= intrinsic_bounds[1]
        ):
            raise ValueError("Require positive intrinsic width and ordered bounds")
        if (
            not np.isfinite(
                [reference_wavelength, max_source_velocity, max_map_coefficient]
            ).all()
            or min(reference_wavelength, max_source_velocity, max_map_coefficient) <= 0
        ):
            raise ValueError("Positive finite wavelength/parameter limits required")
        self.blocks = blocks
        self.keys = list(source_keys)
        self.base = np.asarray(base_wavelengths, float)
        if (
            len(self.keys) != len(self.base)
            or len(set(self.keys)) != len(self.keys)
            or not np.isfinite(self.base).all()
            or np.any(self.base <= 0)
        ):
            raise ValueError(
                "Unique source keys and positive finite wavelengths required"
            )
        self.key_index = {key: i for i, key in enumerate(self.keys)}
        self.nglobal = 1 + len(self.keys)
        self.reference_fiber = reference_fiber
        self.correction_degree = correction_degree
        self.kind = intrinsic_profile
        self.reference_wavelength = reference_wavelength
        self.width_law = width_law
        initial = [intrinsic_fwhm_kms] + [0.0] * len(self.keys)
        low = [intrinsic_bounds[0]] + [-max_source_velocity] * len(self.keys)
        high = [intrinsic_bounds[1]] + [max_source_velocity] * len(self.keys)
        self.layout = []
        self.cache = {}
        self.calls = 0
        for block in blocks:
            data = block.lines.select(block.lines.train)
            training_keys = [
                k for k, train in zip(block.keys, block.lines.train) if train
            ]
            if len(training_keys) != len(data.centers):
                raise ValueError("Line key alignment error")
            index = np.array(
                [
                    self.key_index[k] if s else -1
                    for k, s in zip(training_keys, data.source)
                ]
            )
            evaluator = JointProfile(
                block.model.coefficients.copy(),
                block.model.origin,
                block.model.scale,
                block.model.horder,
                {},
                block.model.chip_offsets,
                block.model.npix,
                kind=self.kind,
            )
            ncoef = evaluator.coefficients.size
            sky = np.flatnonzero(data.source == 0)
            nmap = 0 if block.fiber == reference_fiber else 3 * (correction_degree + 1)
            nlocal = ncoef + len(sky) + nmap
            start = len(initial)
            c = block.model.coefficients
            lo = np.full(c.shape, -0.7)
            hi = np.full(c.shape, 0.7)
            lo[0], hi[0] = -2, 2
            lo[0, 0], hi[0, 0] = 0.3, 4.0
            lo[-1], hi[-1] = -10, 10
            lo[-1, 0], hi[-1, 0] = 0.5, 15.0
            lo[-2], hi[-2] = -0.4, 0.4
            initial.extend(
                np.r_[
                    np.clip(c, lo + 1e-8, hi - 1e-8).ravel(), np.zeros(len(sky) + nmap)
                ]
            )
            low.extend(
                np.r_[
                    lo.ravel(),
                    np.full(len(sky), -0.8),
                    np.full(nmap, -max_map_coefficient),
                ]
            )
            high.extend(
                np.r_[
                    hi.ravel(),
                    np.full(len(sky), 0.8),
                    np.full(nmap, max_map_coefficient),
                ]
            )
            coverage = np.concatenate(
                [
                    np.linspace(o, o + block.model.npix - 1, 100)
                    for o in block.model.chip_offsets
                ]
            )
            layout = dict(
                block=block,
                data=data,
                index=index,
                evaluator=evaluator,
                ncoef=ncoef,
                sky=sky,
                nmap=nmap,
                start=start,
                stop=start + nlocal,
                nlocal=nlocal,
                coverage=coverage,
                vcheck=cheb.chebvander(
                    (coverage - evaluator.origin) / evaluator.scale, c.shape[1] - 1
                ),
            )
            self.layout.append(layout)
        self.initial = np.asarray(initial, float)
        self.bounds = (np.asarray(low), np.asarray(high))
        # Every resonance must be supported by training pixels in >=2 fibers.
        for i, key in enumerate(self.keys):
            if (
                not prediction_only
                and sum(np.any(layout["index"] == i) for layout in self.layout) < 2
            ):
                raise ValueError(
                    f"Resonance {key} needs training data in at least two fibers"
                )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_executor"] = None
        state["cache"] = {}
        return state

    def mapping(self, layout, parameters, lines=None, keys=None):
        """Map common wavelengths to fiber pixels, including smooth corrections."""
        block = layout["block"]
        data = layout["data"] if lines is None else lines
        indices = (
            layout["index"]
            if keys is None
            else np.array(
                [self.key_index[k] if s else -1 for k, s in zip(keys, data.source)]
            )
        )
        use = np.flatnonzero(data.source == 1)
        source = indices[use]
        wave = self.base[source] * np.exp(parameters[1 + source] / CSPEED)
        center = np.zeros(len(use))
        dv = np.zeros(len(use))
        scale = np.zeros(len(use))
        B = np.zeros((len(use), layout["nmap"]))
        Bp = B.copy()
        Bpp = B.copy()
        for chip in range(3):
            m = np.flatnonzero(data.chip[use] == chip)
            if not len(m):
                continue
            pixel, slope = inverse_wave(wave[m], block.waves[chip])
            z = 2 * pixel / (block.model.npix - 1) - 1
            dz = 2 / (block.model.npix - 1)
            if layout["nmap"]:
                j = chip * (self.correction_degree + 1)
                for degree in range(self.correction_degree + 1):
                    coef = np.eye(self.correction_degree + 1)[degree]
                    B[m, j + degree] = cheb.chebval(z, coef)
                    Bp[m, j + degree] = cheb.chebval(z, cheb.chebder(coef)) * dz
                    Bpp[m, j + degree] = (
                        cheb.chebval(z, cheb.chebder(coef, m=2)) * dz**2
                    )
            center[m] = pixel + block.model.chip_offsets[chip]
            dv[m] = slope * wave[m] / CSPEED
            scale[m] = abs(slope) * wave[m] / CSPEED
        tail = parameters[
            layout["start"] + layout["ncoef"] + len(layout["sky"]) : layout["stop"]
        ]
        gradient = Bp @ tail if layout["nmap"] else np.zeros(len(use))
        curvature = Bpp @ tail if layout["nmap"] else np.zeros(len(use))
        if np.any(1 + gradient <= 0):
            raise ValueError("Nonmonotonic corrected pixel map")
        if self.width_law == "constant_frequency":
            scale *= wave / self.reference_wavelength
        shift = np.zeros(len(data.centers))
        shift[use] = center + (B @ tail if layout["nmap"] else 0) - data.centers[use]
        if lines is None:
            shift[layout["sky"]] = parameters[
                layout["start"]
                + layout["ncoef"] : layout["start"]
                + layout["ncoef"]
                + len(layout["sky"])
            ]
        data.intrinsic_scale[use] = scale * (1 + gradient)
        return shift, use, source, dv, scale, B, Bp, gradient, curvature

    def evaluate(self, parameters, jacobian=True):
        """Return whitened training residuals and a block-sparse analytic Jacobian."""
        if (
            jacobian
            and "x" in self.cache
            and np.array_equal(parameters, self.cache["x"])
        ):
            return self.cache["r"], self.cache["j"]
        if getattr(self, "_executor", None) is not None:
            results = list(
                self._executor.map(
                    _evaluate_worker, ((i, parameters) for i in range(len(self.layout)))
                )
            )
            residual = np.concatenate([r for r, j in results])
            jac = vstack([j for r, j in results], format="csr")
            self.cache = dict(x=parameters.copy(), r=residual, j=jac)
            self.calls += 1
            return residual, jac
        residuals = []
        matrices = []
        for layout in self.layout:
            data = layout["data"]
            model = layout["evaluator"]
            ncoef = layout["ncoef"]
            nlocal = layout["nlocal"]
            model.coefficients = parameters[
                layout["start"] : layout["start"] + ncoef
            ].reshape(model.coefficients.shape)
            model.extra = np.array([parameters[0]])
            shift, use, index, dv, scale, B, Bp, gradient, curvature = self.mapping(
                layout, parameters
            )
            physical = model.fields(layout["coverage"])
            if np.any(physical[0] <= 0) or np.any(physical[-1] <= 0):
                # Invalid trust-region trials must have finite cost. Field
                # penalties below retain gradients steering back to validity.
                r = np.full_like(data.flux, 1e4)
                j = np.zeros((*data.flux.shape, nlocal + 2))
            else:
                profile, shared, dc = model.profile(data, shift, True)
                derivative = np.zeros((*data.flux.shape, nlocal + 2))
                derivative[:, :, :ncoef] = shared[:, :, :ncoef]
                for j, i in enumerate(layout["sky"]):
                    derivative[i, :, ncoef + j] = dc[i]
                if layout["nmap"]:
                    derivative[use, :, ncoef + len(layout["sky"]) : nlocal] = (
                        dc[use, :, None] * B[:, None, :]
                        + shared[use, :, -1, None]
                        * parameters[0]
                        * Bp[:, None, :]
                        / (1 + gradient)[:, None, None]
                    )
                derivative[:, :, -2] = shared[:, :, -1]
                derivative[use, :, -1] = (
                    dc[use] * ((1 + gradient) * dv)[:, None]
                    + shared[use, :, -1]
                    * parameters[0]
                    * (
                        (1 + (self.width_law == "constant_frequency")) / CSPEED
                        + curvature * dv / (1 + gradient)
                    )[:, None]
                )
                r, j, _ = project_lines(profile, data, derivative)
            valid = data.valid.ravel()
            r = r.ravel()[valid]
            j = j.reshape(-1, nlocal + 2)[valid]
            # Local dense block plus global width and one resonance per FPI row.
            rr, cc = np.nonzero(j[:, :nlocal])
            values = j[rr, cc]
            rows = [rr]
            cols = [cc + layout["start"]]
            vals = [values]
            widthrows = np.flatnonzero(j[:, -2])
            rows.append(widthrows)
            cols.append(np.zeros(len(widthrows), int))
            vals.append(j[widthrows, -2])
            source_rows = np.repeat(layout["index"], data.flux.shape[1])[valid]
            active = np.flatnonzero((source_rows >= 0) & (j[:, -1] != 0))
            rows.append(active)
            cols.append(1 + source_rows[active])
            vals.append(j[active, -1])
            # Retain the existing soft instrumental-field penalties.
            fields = model.fields(layout["coverage"])
            constraint = np.array(
                [fields[0] - 0.2, fields[-1] - fields[0], fields[-2], fields[-2] - 0.4]
            )
            on = constraint < 0
            on[3] = constraint[3] > 0
            penalty = np.where(on, constraint, 0.0) * self.field_penalty_weight
            pj = np.zeros((4, len(layout["coverage"]), *model.coefficients.shape))
            pj[0, :, 0] = layout["vcheck"]
            pj[1, :, 0] = -layout["vcheck"]
            pj[1, :, -1] = layout["vcheck"]
            pj[2, :, -2] = layout["vcheck"]
            pj[3, :, -2] = layout["vcheck"]
            pj *= on[:, :, None, None] * self.field_penalty_weight
            a, b = np.nonzero(pj.reshape(-1, ncoef))
            rows.append(a + len(r))
            cols.append(b + layout["start"])
            vals.append(pj.reshape(-1, ncoef)[a, b])
            residuals.append(np.r_[r, penalty.ravel()])
            matrices.append(
                csr_matrix(
                    (
                        np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols)),
                    ),
                    shape=(len(r) + penalty.size, len(parameters)),
                )
            )
        residual = np.concatenate(residuals)
        jac = vstack(matrices, format="csr")
        self.cache = dict(x=parameters.copy(), r=residual, j=jac)
        self.calls += 1
        return residual, jac

    def solve(self, *, max_nfev=80, verbose=0):
        """Solve the sparse bounded likelihood; never silently accept nonconvergence."""
        if self.prediction_only:
            raise ValueError("A prediction-only design cannot be optimized")
        return least_squares(
            lambda p: self.evaluate(p)[0],
            self.initial,
            jac=lambda p: self.evaluate(p)[1],
            bounds=self.bounds,
            x_scale="jac",
            tr_solver="lsmr",
            tr_options=dict(atol=1e-6, btol=1e-6, maxiter=250),
            max_nfev=max_nfev,
            ftol=2e-7,
            xtol=1e-8,
            gtol=1e-6,
            verbose=verbose,
        )

    def fingerprint(self):
        """Hash the likelihood inputs and parameter frame for safe checkpoint reuse."""
        digest = hashlib.sha256()
        frame = dict(
            version="shared-source-v1",
            keys=self.keys,
            reference_fiber=self.reference_fiber,
            correction_degree=self.correction_degree,
            kind=self.kind,
            width_law=self.width_law,
            reference_wavelength=self.reference_wavelength,
        )
        if self.field_penalty_weight != 300.0:
            # Only non-default weights enter, so older checkpoints stay valid.
            frame["field_penalty_weight"] = self.field_penalty_weight
        digest.update(json.dumps(frame, sort_keys=True).encode())
        for value in [self.base, *self.bounds]:
            digest.update(np.ascontiguousarray(value).tobytes())
        for block in self.blocks:
            digest.update(
                json.dumps(
                    dict(
                        fiber=block.fiber,
                        keys=block.keys,
                        origin=block.model.origin,
                        scale=block.model.scale,
                        horder=block.model.horder,
                        coefficient_shape=block.model.coefficients.shape,
                    )
                ).encode()
            )
            for name in block.lines.__dataclass_fields__:
                # intrinsic_scale is computed from fitted wavelength maps;
                # initial guesses and provenance do not enter the likelihood.
                if name not in ("provenance", "intrinsic_scale"):
                    value = np.ascontiguousarray(getattr(block.lines, name))
                    digest.update(str((value.shape, value.dtype.str)).encode())
                    digest.update(value.tobytes())
            for value in [block.model.chip_offsets, *block.waves]:
                digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()

    def solve_block(
        self,
        *,
        max_nfev=80,
        verbose=0,
        ftol=2e-7,
        checkpoint_file=None,
        evaluation_workers=1,
    ):
        """Solve jointly, optionally evaluating independent pixel blocks in parallel.

        The shared source system and all optimization decisions remain in the
        parent. Workers evaluate the identical per-fiber likelihood/Jacobian;
        source wavelengths/widths are never optimized independently in workers.
        """
        if self.prediction_only:
            raise ValueError("A prediction-only design cannot be optimized")
        if (
            int(evaluation_workers) != evaluation_workers
            or not 1 <= evaluation_workers <= 8
        ):
            raise ValueError("evaluation_workers must be an integer in 1..8")
        if evaluation_workers == 1:
            return self._solve_block_serial_driver(
                max_nfev=max_nfev,
                verbose=verbose,
                ftol=ftol,
                checkpoint_file=checkpoint_file,
            )
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        with ProcessPoolExecutor(
            max_workers=int(evaluation_workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_evaluate_worker,
            initargs=(self,),
        ) as pool:
            self._executor = pool
            self.cache = {}
            try:
                return self._solve_block_serial_driver(
                    max_nfev=max_nfev,
                    verbose=verbose,
                    ftol=ftol,
                    checkpoint_file=checkpoint_file,
                )
            finally:
                self._executor = None

    def _solve_block_serial_driver(
        self, *, max_nfev=80, verbose=0, ftol=2e-7, checkpoint_file=None
    ):
        """Damped Gauss--Newton with exact elimination of each fiber block.

        Uses the same residual/Jacobian as solve(), but the coupled dense solve
        is only the shared source system, not all fiber parameters. A projected
        bounded step is accepted only when its actual cost decreases. Failed
        trials increase damping; no partially optimized solution is labeled
        converged. This avoids iterative sparse linear-solve bottlenecks for
        hundreds of fibers. Formal covariance is computed separately without
        the numerical damping.
        """
        from scipy.linalg import cho_factor, cho_solve

        if not np.isfinite(ftol) or not 0 < ftol < 1:
            raise ValueError("ftol must be finite and between 0 and 1")
        x = self.initial.copy()
        fingerprint = self.fingerprint()
        checkpoint = None if checkpoint_file is None else Path(checkpoint_file)
        restored = False
        damping = 1e-3
        if checkpoint is not None and checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if str(saved["fingerprint"]) != fingerprint:
                    raise ValueError(
                        "Optimizer checkpoint does not match data/model; use a new output directory"
                    )
                x = np.asarray(saved["parameters"], float).copy()
                damping = float(saved["damping"])
                saved_ftol = float(saved["ftol"]) if "ftol" in saved else 2e-7
                restored = bool(saved["converged"]) and ftol >= saved_ftol
            if (
                x.shape != self.initial.shape
                or not np.isfinite(x).all()
                or np.any(x < self.bounds[0])
                or np.any(x > self.bounds[1])
            ):
                raise ValueError("Invalid optimizer checkpoint parameters")

        def save_checkpoint(converged):
            if checkpoint is None:
                return
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_name(checkpoint.name + ".tmp")
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    parameters=x,
                    fingerprint=fingerprint,
                    damping=damping,
                    converged=bool(converged),
                    ftol=ftol,
                    not_an_instrumental_calibration=True,
                )
            temporary.replace(checkpoint)

        r, j = self.evaluate(x)
        cost = 0.5 * float(r @ r)
        nfev = 1
        success = restored
        message = (
            "Reused converged optimizer checkpoint"
            if restored
            else "Maximum function evaluations reached"
        )
        if verbose:
            print("evaluation cost shared_FPI_FWHM damping", flush=True)
        save_checkpoint(restored)
        while nfev < max_nfev and not success:
            csc = j.tocsc()
            global_j = csc[:, : self.nglobal]
            gg = np.asarray(global_j.T @ r).ravel()
            hg = (global_j.T @ global_j).toarray()
            # Freeze variables at a limit only when their gradient points out
            # of the feasible interval. Post-hoc clipping alone can reverse a
            # correlated Gauss--Newton descent direction.
            gx = x[: self.nglobal]
            tolerance = 1e-7 * np.maximum(1.0, abs(gx))
            global_active = (
                (gx - self.bounds[0][: self.nglobal] <= tolerance) & (gg > 0)
            ) | ((self.bounds[1][: self.nglobal] - gx <= tolerance) & (gg < 0))
            hg[global_active, :] = 0
            hg[:, global_active] = 0
            hg[global_active, global_active] = 1.0
            gg[global_active] = 0
            dg = np.maximum(np.diag(hg), 1e-12)
            pieces = []
            for layout in self.layout:
                local = csc[:, layout["start"] : layout["stop"]]
                h = (local.T @ local).toarray()
                active = np.r_[0, 1 + np.unique(layout["index"][layout["index"] >= 0])]
                cross = (local.T @ global_j[:, active]).toarray()
                g = np.asarray(local.T @ r).ravel()
                sl = slice(layout["start"], layout["stop"])
                lx = x[sl]
                tolerance = 1e-7 * np.maximum(1.0, abs(lx))
                local_active = ((lx - self.bounds[0][sl] <= tolerance) & (g > 0)) | (
                    (self.bounds[1][sl] - lx <= tolerance) & (g < 0)
                )
                h[local_active, :] = 0
                h[:, local_active] = 0
                h[local_active, local_active] = 1.0
                g[local_active] = 0
                cross[local_active, :] = 0
                cross[:, global_active[active]] = 0
                pieces.append(
                    (layout, h, cross, g, np.maximum(np.diag(h), 1e-12), active)
                )
            accepted = False
            for trial in range(15):
                schur = hg + np.diag(damping * dg)
                rhs = -gg.copy()
                factors = []
                try:
                    for layout, h, cross, g, diag, active in pieces:
                        factor = cho_factor(
                            h + np.diag(damping * diag), check_finite=False
                        )
                        invcross = cho_solve(factor, cross, check_finite=False)
                        invg = cho_solve(factor, g, check_finite=False)
                        schur[np.ix_(active, active)] -= cross.T @ invcross
                        rhs[active] += cross.T @ invg
                        factors.append((layout, invcross, invg, active))
                    ds = np.linalg.solve((schur + schur.T) / 2, rhs)
                except np.linalg.LinAlgError:
                    damping *= 10
                    continue
                step = np.zeros(len(x))
                step[: self.nglobal] = ds
                for layout, invcross, invg, active in factors:
                    step[layout["start"] : layout["stop"]] = (
                        -invg - invcross @ ds[active]
                    )
                candidate = np.clip(
                    x + step, self.bounds[0] + 1e-12, self.bounds[1] - 1e-12
                )
                step = candidate - x
                newr, newj = self.evaluate(candidate)
                nfev += 1
                newcost = 0.5 * float(newr @ newr)
                if verbose:
                    print(nfev, newcost, candidate[0], damping, flush=True)
                if np.isfinite(newcost) and newcost < cost:
                    change = cost - newcost
                    x, r, j, cost = candidate, newr, newj, newcost
                    damping = max(damping / 3, 1e-10)
                    accepted = True
                    save_checkpoint(False)
                    if change < ftol * max(cost, 1.0) and nfev > 3:
                        success = True
                        message = "Cost convergence in block Schur solver"
                    break
                damping *= 10
                if np.linalg.norm(step) < 1e-10 * (np.linalg.norm(x) + 1e-10):
                    # A stationary constrained solution must also have small
                    # projected, curvature-scaled gradient to be accepted.
                    gradient = np.asarray(j.T @ r).ravel()
                    norm = np.sqrt(
                        np.maximum(np.asarray(j.multiply(j).sum(axis=0)).ravel(), 1e-30)
                    )
                    projected = gradient.copy()
                    projected[(x - self.bounds[0] < 1e-8) & (gradient > 0)] = 0
                    projected[(self.bounds[1] - x < 1e-8) & (gradient < 0)] = 0
                    if np.max(abs(projected) / norm) < 1e-4:
                        success = True
                        message = "Projected-gradient convergence in block Schur solver"
                    break
                if nfev >= max_nfev:
                    break
            if success:
                break
            if not accepted:
                message = "No decreasing block step; inspect degeneracy/bounds"
                break
        r, j = self.evaluate(x)
        save_checkpoint(success)
        return OptimizeResult(
            x=x,
            fun=r,
            jac=j,
            cost=0.5 * float(r @ r),
            nfev=nfev,
            optimality=float(np.max(abs(np.asarray(j.T @ r).ravel()))),
            success=success,
            message=message,
            status=2 if success else 0,
        )

    def shared_covariance(self, jacobian):
        """Marginalized shared covariance via local Schur complements, without
        constructing the full dense all-fiber normal matrix. Errors are formal,
        conditional on the adopted model; no chi-square rescaling is applied.
        """
        jacobian = jacobian.tocsc()
        global_j = jacobian[:, : self.nglobal]
        normal = (global_j.T @ global_j).toarray()
        for layout in self.layout:
            local = jacobian[:, layout["start"] : layout["stop"]]
            h = (local.T @ local).toarray()
            active = np.r_[0, 1 + np.unique(layout["index"][layout["index"] >= 0])]
            cross = (local.T @ global_j[:, active]).toarray()
            local_norm = np.sqrt(np.maximum(np.diag(h), 1e-30))
            scaled_h = h / local_norm[:, None] / local_norm[None, :]
            scaled_cross = cross / local_norm[:, None]
            normal[np.ix_(active, active)] -= (
                scaled_cross.T @ np.linalg.pinv(scaled_h, rcond=1e-12) @ scaled_cross
            )
        normal = (normal + normal.T) / 2
        norm = np.sqrt(np.maximum(np.diag(normal), 1e-30))
        scaled = normal / norm[:, None] / norm[None, :]
        eigen = np.linalg.eigvalsh(scaled)
        if eigen[0] <= 1e-9 * eigen[-1]:
            return None
        return np.linalg.inv(scaled) / norm[:, None] / norm[None, :]


_PREPARE_CONTEXT = None


def _initialize_prepare_worker(context):
    global _PREPARE_CONTEXT
    _PREPARE_CONTEXT = context


def _prepare_worker(fiber):
    return _prepare_worker_data(fiber, _PREPARE_CONTEXT)


def _prepare_worker_data(fiber, context):
    (
        sky_files,
        fpi_files,
        line_catalog,
        halfwidth,
        min_snr,
        min_airglow_lines,
        catalog,
        fpi_min_snr,
        max_fpi_lines_per_chip,
        reference_wavelength,
        width_law,
        fpi_peak_table,
        fpiwaves,
        skywaves,
        initial_models,
        horder,
        degree,
    ) = (
        context[k]
        for k in [
            "sky_files",
            "fpi_files",
            "line_catalog",
            "halfwidth",
            "min_snr",
            "min_airglow_lines",
            "catalog",
            "fpi_min_snr",
            "max_fpi_lines_per_chip",
            "reference_wavelength",
            "width_law",
            "fpi_peak_table",
            "fpiwaves",
            "skywaves",
            "initial_models",
            "horder",
            "degree",
        ]
    )
    candidate = None
    logger = None
    names = {name.upper(): name for name in catalog.colnames}
    try:
        sky = load_calibration_windows(
            sky_files,
            fiber=fiber,
            line_catalog=line_catalog,
            halfwidth=halfwidth,
            min_snr=min_snr,
            min_lines_per_chip=0,
        )
        sky, offsets, npix = pixel_line_windows(sky, sky_files, fiber)
        sky = _unique_sky_pixels(sky)
        if (
            sky.train.sum() < min_airglow_lines
            or len(np.unique(sky.chip[sky.train])) < 2
        ):
            raise ValueError("Insufficient airglow anchors")
        fpi, fpix = load_fpi_windows(
            fpi_files,
            fiber=fiber,
            chip_offsets=offsets,
            catalog=catalog,
            halfwidth=halfwidth,
            min_snr=fpi_min_snr,
            max_lines_per_chip=max_fpi_lines_per_chip,
            reference_wavelength=reference_wavelength,
            width_law=width_law,
            peak_table=fpi_peak_table,
        )
        if fpix != npix:
            raise ValueError("Incompatible sky/FPI sampling")
        waves = [
            (fpiwaves[c] if fpiwaves[c] is not None else skywaves[c])[
                300 - fiber
            ].copy()
            for c in range(3)
        ]
        keys = []
        measured = []
        keep = []
        for i in range(len(fpi.centers)):
            c = int(fpi.chip[i])
            wave = waves[c]
            inverse_wave(np.median(wave), wave)
            pixel = fpi.centers[i] - offsets[c]
            ww = float(np.interp(pixel, np.arange(npix), wave))
            rows = np.flatnonzero(
                np.char.lower(np.asarray(catalog[names["CHIP"]]).astype(str))
                == "abc"[c]
            )
            if len(rows) < 2:
                raise ValueError("Need >=2 catalog resonances per chip")
            values = np.asarray(catalog[names["WAVE"]][rows], float)
            order = np.argsort(values)
            values = values[order]
            rows = rows[order]
            j = int(np.argmin(abs(values - ww)))
            spacing = min(
                values[j] - values[j - 1] if j else np.inf,
                values[j + 1] - values[j] if j + 1 < len(values) else np.inf,
            )
            if abs(ww - values[j]) > 0.35 * spacing:
                continue
            # Catalog row is unique and stable within this catalog, unlike peak number.
            keys.append(f"{c}:{int(rows[j])}")
            measured.append(ww)
            keep.append(i)
        mask = np.zeros(len(fpi.centers), bool)
        mask[keep] = True
        fpi = fpi.select(mask)
        if len(set(keys)) != len(keys):
            raise ValueError("Ambiguous resonance assignment within a fiber")
        if any(np.sum(fpi.chip == c) < 4 for c in range(3)):
            raise ValueError("Too few identified resonances per chip")
        n = len(sky.centers)
        co = np.zeros((n, 5))
        ratio = np.zeros((n, 5))
        co[:, :2] = sky.separation[:, None] * [-0.5, 0.5]
        ratio[:, :2] = 0.5
        sky = JointLines(
            **{k: getattr(sky, k) for k in LineWindows.__dataclass_fields__},
            source=np.zeros(n, int),
            intrinsic_scale=np.zeros(n),
            component_offsets=co,
            component_ratios=ratio,
        )
        provenance = dict(
            sky.provenance, fpi_files=fpi.provenance.get("fpi_files"), fiber=fiber
        )
        combined = JointLines(
            **{
                k: (
                    provenance
                    if k == "provenance"
                    else np.concatenate([getattr(sky, k), getattr(fpi, k)])
                )
                for k in JointLines.__dataclass_fields__
            }
        )
        model = initial_models.get(fiber)
        if model is None:
            coef = np.zeros((horder + 1, degree + 1))
            coef[0, 0] = 1.1
            coef[-2, 0] = 0.04
            coef[-1, 0] = 4.0
            origin = float(np.mean([combined.centers.min(), combined.centers.max()]))
            scale = float(np.ptp(combined.centers) / 2)
            model = NativePixelLSF(coef, origin, scale, horder, {}, offsets, npix)
        if (
            not isinstance(model, NativePixelLSF)
            or model.coefficients.shape != (horder + 1, degree + 1)
            or not np.allclose(model.chip_offsets, offsets, atol=1e-6, rtol=0)
            or model.npix != npix
        ):
            raise ValueError(
                "Initial model must use the requested degree/order and measured fiber geometry"
            )
        candidate = (
            FiberBlock(fiber, combined, model, waves, [None] * n + keys),
            measured,
        )
        message = "PREPARED"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        message = str(exc)
    if logger:
        logger.info("Shared LSF preparation fiber %s: %s", fiber, message)

    return fiber, candidate, message


def prepare_ensemble(
    sky_files,
    fpi_files,
    *,
    fibers,
    line_catalog=None,
    fpi_catalog=None,
    observatory=None,
    initial_models=None,
    degree=3,
    horder=5,
    halfwidth=16,
    min_snr=15.0,
    fpi_min_snr=30.0,
    max_fpi_lines_per_chip=32,
    fpi_peak_table=None,
    min_airglow_lines=6,
    reference_wavelength=16000.0,
    width_law="constant_frequency",
    max_time_separation_days=1.0,
    logger=None,
    workers=4,
    known_source_wavelengths=None,
):
    """Load and identify shared resonances using *fiber-specific* wavelength maps.

    FPI wavelength extensions are used when available; otherwise the same-night
    sky map is the initial map, with fitted FPI-frame corrections. This replaces
    the median-catalog dispersion proxy in the independent fitter. Associations
    must fall within 35% of a resonance spacing. Fiber-local Gaussian peak numbers
    are never treated as cross-fiber identifiers. Invalid fibers are recorded.
    At least two training fibers must support each fitted shared resonance.
    """
    fibers = list(fibers)
    if (
        len(fibers) < (1 if known_source_wavelengths is not None else 2)
        or len(set(fibers)) != len(fibers)
        or any(int(f) != f or not 1 <= f <= 300 for f in fibers)
    ):
        raise ValueError("At least two unique physical fibers in 1..300 required")
    fibers = [int(f) for f in fibers]
    from .native_lsf import default_line_catalog

    if len(sky_files) != 3 or len(fpi_files) != 3:
        raise ValueError("Three sky and three FPI chip files required")
    dates = []
    for paths in (sky_files, fpi_files):
        header = fits.getheader(paths[0])
        date = header.get("DATE-OBS")
        if not date:
            raise ValueError("Shared fitting requires known exposure dates")
        dates.append(Time(date))
    separation = abs(float((dates[1] - dates[0]).to_value("day")))
    if (
        not np.isfinite(max_time_separation_days)
        or max_time_separation_days < 0
        or separation > max_time_separation_days
    ):
        raise ValueError("Shared sky/FPI exposures must be contemporaneous")
    line_catalog = default_line_catalog() if line_catalog is None else line_catalog
    if isinstance(line_catalog, (str, Path)):
        line_catalog = Table.read(line_catalog, format="ascii.commented_header")
    if fpi_catalog is None and observatory is None:
        header = fits.getheader(fpi_files[0])
        site = " ".join(
            str(header.get(k, "")) for k in ("OBSERVAT", "TELESCOP", "INSTRUME")
        ).lower()
        if any(k in site for k in ("lco", "du pont", "dupont", "apogee-s")):
            observatory = "lco"
        elif any(k in site for k in ("apo", "sdss 2-5", "sdss 2.5")):
            observatory = "apo"
        else:
            raise ValueError(
                "Cannot identify observatory; supply observatory or fpi_catalog"
            )
    fpi_catalog = (
        default_fpi_catalog(observatory) if fpi_catalog is None else fpi_catalog
    )
    catalog = (
        Table.read(fpi_catalog) if isinstance(fpi_catalog, (str, Path)) else fpi_catalog
    )
    names = {name.upper(): name for name in catalog.colnames}
    if not {"WAVE", "CHIP"} <= names.keys():
        raise ValueError("FPI catalog requires WAVE and CHIP")
    skywaves = []
    fpiwaves = []
    for sky_path, fpi_path in zip(sky_files, fpi_files):
        with fits.open(sky_path) as h:
            skywaves.append(np.asarray(h[4].data, float).copy())
        with fits.open(fpi_path) as h:
            fpiwaves.append(
                np.asarray(h[4].data, float).copy()
                if len(h) > 4
                and h[4].data is not None
                and h[4].data.shape == skywaves[-1].shape
                else None
            )
    candidates = []
    status = {}
    initial_models = {} if initial_models is None else initial_models
    if int(workers) != workers or workers < 1 or workers > 8:
        raise ValueError("workers must be an integer in 1..8")
    if fpi_peak_table is None:
        first = Path(fpi_files[0])
        prefix = first.name.split("1D")[0]
        exposure = first.name.split("-")[-1].split(".")[0]
        inferred = first.parent / (prefix + "FPILines-" + exposure + ".fits")
        if inferred.is_file():
            fpi_peak_table = inferred
    if isinstance(fpi_peak_table, (str, Path)):
        fpi_peak_table = Table.read(fpi_peak_table)

    context = dict(
        sky_files=sky_files,
        fpi_files=fpi_files,
        line_catalog=line_catalog,
        halfwidth=halfwidth,
        min_snr=min_snr,
        min_airglow_lines=min_airglow_lines,
        catalog=catalog,
        fpi_min_snr=fpi_min_snr,
        max_fpi_lines_per_chip=max_fpi_lines_per_chip,
        reference_wavelength=reference_wavelength,
        width_law=width_law,
        fpi_peak_table=fpi_peak_table,
        fpiwaves=fpiwaves,
        skywaves=skywaves,
        initial_models=initial_models,
        horder=horder,
        degree=degree,
    )
    if workers == 1:
        results = (_prepare_worker_data(f, context) for f in fibers)
        for fiber, candidate, message in results:
            status[fiber] = message
            if candidate is not None:
                candidates.append(candidate)
            if logger:
                logger.info("Shared LSF preparation fiber %s: %s", fiber, message)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing

        # Spawn is safe with existing numerical-library threads and on macOS;
        # worker functions are module-level and receive input tables once.
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_prepare_worker,
            initargs=(context,),
        ) as pool:
            for future in as_completed(
                [pool.submit(_prepare_worker, f) for f in fibers]
            ):
                fiber, candidate, message = future.result()
                status[fiber] = message
                if candidate is not None:
                    candidates.append(candidate)
                if logger:
                    logger.info("Shared LSF preparation fiber %s: %s", fiber, message)
    candidates.sort(key=lambda item: item[0].fiber)
    # Rotate validation by fiber, so each source wavelength is learned only
    # from other (training) pixels when predicting this fiber's held-out peak.
    wavelength_samples = {}
    support = {}
    for block, measured in candidates:
        for i, (key, ww) in enumerate(
            zip([k for k in block.keys if k is not None], measured)
        ):
            resonance = int(key.split(":")[1])
            train = (resonance + block.fiber) % 4 != 0
            fpi_indices = np.flatnonzero(block.lines.source == 1)
            block.lines.train[fpi_indices[i]] = train
            if train:
                wavelength_samples.setdefault(key, []).append(ww)
                support.setdefault(key, set()).add(block.fiber)
    if known_source_wavelengths is None:
        source_keys = sorted(k for k in support if len(support[k]) >= 2)
        base = np.array([np.median(wavelength_samples[k]) for k in source_keys])
    else:
        observed = {k for block, _ in candidates for k in block.keys if k is not None}
        source_keys = sorted(observed.intersection(known_source_wavelengths))
        base = np.array([known_source_wavelengths[k] for k in source_keys], float)
    allowed = set(source_keys)
    blocks = []
    for block, _ in candidates:
        keep = np.array(
            [s == 0 or k in allowed for s, k in zip(block.lines.source, block.keys)]
        )
        block.keys = [k for k, ok in zip(block.keys, keep) if ok]
        block.lines = block.lines.select(keep)
        if all(
            np.sum(
                (block.lines.source == 1) & (block.lines.chip == c) & block.lines.train
            )
            >= 3
            for c in range(3)
        ):
            blocks.append(block)
        else:
            status[
                block.fiber
            ] = "Insufficient shared training resonances after cross-fiber matching"
    # Filtering must not silently leave a resonance supported by only one fiber.
    # Such a small/disconnected request needs a different fiber selection.
    if len(blocks) < (1 if known_source_wavelengths is not None else 2):
        raise RuntimeError("Fewer than two usable shared-fit fibers: " + str(status))
    return (
        blocks,
        source_keys,
        base,
        status,
        dict(
            time_separation_days=separation,
            sky_files=[str(x) for x in sky_files],
            fpi_files=[str(x) for x in fpi_files],
            fpi_catalog=str(fpi_catalog)
            if isinstance(fpi_catalog, (str, Path))
            else "supplied table",
            wavelength_maps=[
                "FPI extension" if w is not None else "same-night sky extension"
                for w in fpiwaves
            ],
        ),
    )


def fit_shared_native(
    sky_files,
    fpi_files,
    *,
    fibers=None,
    reference_fiber=22,
    initial_models=None,
    correction_degree=2,
    intrinsic_profile="lorentzian",
    intrinsic_fwhm_kms=1.4,
    intrinsic_bounds=(0.05, 5.0),
    reference_wavelength=16000.0,
    width_law="constant_frequency",
    max_source_velocity=10.0,
    max_map_coefficient=0.8,
    field_penalty_weight=300.0,
    max_nfev=80,
    wing_fraction_tolerance=0.01,
    logger=None,
    output_directory=None,
    verbose=0,
    on_error="record",
    solver="block",
    prepared=None,
    evaluation_workers=None,
    ftol=1e-5,
    **preparation_options,
):
    """Return an instrumental NativeLSFCalibration with one shared FPI source.

    Parameters follow prepare_ensemble, plus a reference fiber fixing the map
    gauge and correction_degree (0..3) for per-chip pixel-map polynomials.
    field_penalty_weight scales the soft penalties that keep each fiber's
    instrumental fields physical (core width >= 0.2 px, wing width >= core
    width, wing fraction in [0, 0.4]). With one shared source width each
    fiber's instrument absorbs the source mismatch and its wing fraction can
    end slightly outside [0, 0.4]; wing_fraction_tolerance (default 0.01,
    twice the per-fiber default) accepts such fibers flagged
    FIELD_BOUND_TOLERANCE instead of rejecting them. The
    default source has one Lorentzian intrinsic FWHM at 16,000 Angstrom shared
    by every fitted fiber, with a constant-frequency wavelength law. Each
    catalog-associated resonance has one fitted wavelength. Absolute source
    wavelengths inherit the reference fiber's wavelength calibration.

    prepared optionally supplies the unchanged tuple returned by
    prepare_ensemble for repeated solver comparisons without loading again.
    Input path/fiber identities are checked; the caller must ensure the raw
    data and selection options have not changed. initial_models can provide
    existing NativePixelLSF starting values with matching geometry/degree.

    Missing/invalid input fibers are recorded, not silently assigned independent
    source widths. Nonconvergence raises and never exports a partial solution.
    Instrumental-field failures are recorded after fitting. The returned
    provenance['shared_fpi'] contains source wavelengths, map corrections and
    optimizer diagnostics. Exported NativePixelLSF objects exclude intrinsic
    broadening. Held-out pixels never enter the training likelihood. Their
    shape-only validation fits individual centers, explicitly separate from
    the common-wavelength training constraint.
    """
    from .native_lsf import NativeLSFCalibration

    fibers = list(range(1, 301)) if fibers is None else list(fibers)
    if (
        len(fibers) < 2
        or len(set(fibers)) != len(fibers)
        or any(int(f) != f or not 1 <= f <= 300 for f in fibers)
    ):
        raise ValueError("At least two unique physical fibers in 1..300 required")
    if on_error not in ("record", "raise"):
        raise ValueError("on_error must be record or raise")
    fibers = [int(f) for f in fibers]
    if reference_fiber not in fibers:
        raise ValueError("reference_fiber must be included in fibers")
    start = time.perf_counter()
    if prepared is None:
        blocks, keys, base, status, provenance = prepare_ensemble(
            sky_files,
            fpi_files,
            fibers=fibers,
            initial_models=initial_models,
            reference_wavelength=reference_wavelength,
            width_law=width_law,
            logger=logger,
            **preparation_options,
        )
    else:
        blocks, keys, base, status, provenance = prepared
        status, provenance = dict(status), deepcopy(provenance)
        if (
            set(status) != set(fibers)
            or provenance.get("sky_files") != [str(p) for p in sky_files]
            or provenance.get("fpi_files") != [str(p) for p in fpi_files]
        ):
            raise ValueError("Prepared windows do not match requested inputs/fibers")
        separation = provenance.get("time_separation_days")
        limit = preparation_options.get("max_time_separation_days", 1.0)
        if (
            separation is None
            or not np.isfinite(separation)
            or not np.isfinite(limit)
            or limit < 0
            or separation > limit
        ):
            raise ValueError("Prepared sky/FPI windows are not contemporaneous")
    if on_error == "raise" and len(blocks) != len(fibers):
        raise RuntimeError("Invalid input fibers in shared fit: " + str(status))
    problem = EnsembleProblem(
        blocks,
        keys,
        base,
        reference_fiber=reference_fiber,
        correction_degree=correction_degree,
        intrinsic_profile=intrinsic_profile,
        intrinsic_fwhm_kms=intrinsic_fwhm_kms,
        intrinsic_bounds=intrinsic_bounds,
        reference_wavelength=reference_wavelength,
        width_law=width_law,
        max_source_velocity=max_source_velocity,
        max_map_coefficient=max_map_coefficient,
        field_penalty_weight=field_penalty_weight,
    )
    if solver not in ("block", "sparse"):
        raise ValueError("solver must be block or sparse")
    checkpoint = (
        None
        if output_directory is None
        else Path(output_directory) / "optimizer-checkpoint.npz"
    )
    if evaluation_workers is None:
        evaluation_workers = (
            1 if len(blocks) < 8 else preparation_options.get("workers", 4)
        )
    if solver == "block":
        fit = problem.solve_block(
            max_nfev=max_nfev,
            verbose=verbose,
            checkpoint_file=checkpoint,
            evaluation_workers=evaluation_workers,
            ftol=ftol,
        )
    else:
        fit = problem.solve(max_nfev=max_nfev, verbose=verbose)
    if not fit.success:
        raise RuntimeError("Shared FPI optimizer did not converge: " + fit.message)
    covariance = problem.shared_covariance(fit.jac)
    error = None if covariance is None else float(np.sqrt(max(covariance[0, 0], 0)))
    wavelength = base * np.exp(fit.x[1 : problem.nglobal] / CSPEED)
    summary = dict(
        intrinsic_fwhm_kms=float(fit.x[0]),
        intrinsic_error_kms=error,
        intrinsic_profile=intrinsic_profile,
        reference_wavelength=reference_wavelength,
        width_law=width_law,
        reference_fiber=reference_fiber,
        correction_degree=correction_degree,
        source_lines=[
            dict(key=k, wavelength_angstrom=float(w), velocity_offset_kms=float(v))
            for k, w, v in zip(keys, wavelength, fit.x[1 : problem.nglobal])
        ],
        source_wavelength_frame="reference fiber initial wavelength map; one value per resonance per exposure",
        nfev=int(fit.nfev),
        optimality=float(fit.optimality),
        optimality_scope="raw unscaled gradient for block solver; convergence uses cost or projected-gradient criteria"
        if solver == "block"
        else "SciPy sparse solver metric",
        evaluation_workers=int(evaluation_workers),
        relative_cost_tolerance=float(ftol) if solver == "block" else 2e-7,
        message=fit.message,
        training_chi2=float(np.sum(fit.fun**2)),
        includes_field_penalties=True,
        sparse_jacobian_bytes=int(
            fit.jac.data.nbytes + fit.jac.indices.nbytes + fit.jac.indptr.nbytes
        ),
        number_parameters=len(fit.x),
        number_residuals=len(fit.fun),
        formal_error_scope="linearized, nuisance-marginalized; excludes model/systematic errors and active-bound effects",
        map_corrections={},
        held_out_validation="shape only: independent validation center fitted; held-out pixels excluded from all source/instrument training",
    )
    models = {}
    for layout in problem.layout:
        block = layout["block"]
        evaluator = layout["evaluator"]
        evaluator.coefficients = (
            fit.x[layout["start"] : layout["start"] + layout["ncoef"]]
            .reshape(evaluator.coefficients.shape)
            .copy()
        )
        evaluator.extra = np.array([fit.x[0]])
        model = NativePixelLSF(
            evaluator.coefficients.copy(),
            evaluator.origin,
            evaluator.scale,
            evaluator.horder,
            {},
            evaluator.chip_offsets,
            evaluator.npix,
        )
        tail = fit.x[
            layout["start"] + layout["ncoef"] + len(layout["sky"]) : layout["stop"]
        ]
        summary["map_corrections"][str(block.fiber)] = (
            tail.reshape(3, correction_degree + 1).tolist()
            if len(tail)
            else np.zeros((3, correction_degree + 1)).tolist()
        )
        try:
            check = _check_instrument_fields(
                model.fields(layout["coverage"]), wing_fraction_tolerance,
                fixed_wing=getattr(model, "fixed_wing", None) is not None
                or int(getattr(model, "wing_type", 1)) != 1,
            )
        except RuntimeError as exc:
            if on_error == "raise":
                raise RuntimeError(f"Shared LSF fiber {block.fiber}: {exc}") from exc
            status[block.fiber] = str(exc)
            continue
        full = deepcopy(block.lines)
        shift, *_ = problem.mapping(layout, fit.x, lines=full, keys=block.keys)
        validation, _, held = evaluate_held_out(evaluator, full)
        flag = ["FIELD_BOUND_TOLERANCE"] if check["near_boundary"] else []
        if covariance is None:
            flag.append("SHARED_UNCERTAINTY_UNIDENTIFIED")
        if min(fit.x[0] - intrinsic_bounds[0], intrinsic_bounds[1] - fit.x[0]) < max(
            0.01 * (intrinsic_bounds[1] - intrinsic_bounds[0]), 2 * (error or 0)
        ):
            flag.append("WIDTH_NEAR_BOUND")
        model.diagnostics = dict(
            fiber=block.fiber,
            degree=model.coefficients.shape[1] - 1,
            horder=model.horder,
            validation=[v for v, s in zip(validation, held.source) if s == 0],
            fpi_validation=[v for v, s in zip(validation, held.source) if s == 1],
            shared_fpi_centers=[
                dict(
                    key=k,
                    chip=int(c),
                    predicted_native_pixel=float(p + o),
                    wavelength_angstrom=float(wavelength[problem.key_index[k]]),
                )
                for k, c, p, o, s in zip(
                    block.keys, full.chip, full.centers, shift, full.source
                )
                if s == 1
            ],
            joint_fpi=dict(
                shared=True,
                profile=intrinsic_profile,
                fwhm_kms_at_reference=float(fit.x[0]),
                fwhm_error_kms=error,
                fitted=True,
                width_law=width_law,
                reference_wavelength=reference_wavelength,
                field_check=check,
                source_centers_free=False,
                source_wavelengths_shared=True,
                reference_fiber=reference_fiber,
                quality="+".join(flag) if flag else "OK",
                time_separation_days=provenance["time_separation_days"],
                training_airglow=int(
                    np.sum(block.lines.train & (block.lines.source == 0))
                ),
                training_fpi=int(np.sum(block.lines.train & (block.lines.source == 1))),
            ),
        )
        models[block.fiber] = model
        status[block.fiber] = "OK"
    if not models:
        raise RuntimeError("No accepted instrumental LSFs after shared fit")
    summary["training_fibers"] = [b.fiber for b in blocks]
    summary["field_rejected_fibers"] = [
        b.fiber for b in blocks if b.fiber not in models
    ]
    summary["source_fit_includes_rejected_instrument_models"] = bool(
        summary["field_rejected_fibers"]
    )
    summary["seconds"] = time.perf_counter() - start
    summary["accepted_fibers"] = len(models)
    provenance.update(
        shared_fpi=summary, coordinate="pixel", fiber_mapping="row=300-fiber"
    )
    calibration = NativeLSFCalibration(models, status, provenance)
    if output_directory is not None:
        out = Path(output_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "shared-fpi.json").write_text(
            json.dumps(dict(summary=summary, status=status), indent=2) + "\n"
        )
        for fiber, model in models.items():
            model.save(out / f"fiber-{fiber:03d}.npz", overwrite=True)
    return calibration


def validate_shared_calibration(
    calibration,
    sky_files,
    fpi_files,
    *,
    fibers=None,
    independent_models=None,
    logger=None,
    **options,
):
    """Validate shapes and shared wavelengths on the same held-out pixel windows.

    The ensemble parameters are held fixed. Each held-out peak is recentered
    only for the shape diagnostic, never to update source/instrument training.
    Its free-center optimum minus the shared-wavelength prediction tests the
    wavelength constraint out of sample. Optional independent models are scored
    on these *same* held-out pixels; their own inferred FPI width and original
    dispersion proxy are retained. An initializer lacking an independent FPI
    fit is explicitly labeled as an airglow comparison, with the ensemble FPI
    width assumed. This helper does not refit the calibration.
    """
    info = calibration.provenance["shared_fpi"]
    source = {row["key"]: row["wavelength_angstrom"] for row in info["source_lines"]}
    fibers = sorted(calibration.models) if fibers is None else list(fibers)
    models = {f: calibration.model(f) for f in fibers}
    first = next(iter(models.values()))
    blocks, keys, base, status, _ = prepare_ensemble(
        sky_files,
        fpi_files,
        fibers=fibers,
        initial_models=models,
        degree=first.coefficients.shape[1] - 1,
        horder=first.horder,
        reference_wavelength=info["reference_wavelength"],
        width_law=info["width_law"],
        logger=logger,
        known_source_wavelengths=source,
        **options,
    )
    if any(k not in source for k in keys):
        raise ValueError(
            "Validation selections include resonances absent from fitted source; use training selection options"
        )
    problem = EnsembleProblem(
        blocks,
        keys,
        base,
        reference_fiber=info["reference_fiber"],
        correction_degree=info["correction_degree"],
        intrinsic_profile=info["intrinsic_profile"],
        intrinsic_fwhm_kms=info["intrinsic_fwhm_kms"],
        reference_wavelength=info["reference_wavelength"],
        width_law=info["width_law"],
        prediction_only=True,
    )
    x = problem.initial.copy()
    x[1 : problem.nglobal] = CSPEED * np.log(np.array([source[k] for k in keys]) / base)
    rows = []
    for layout in problem.layout:
        block = layout["block"]
        full = deepcopy(block.lines)
        original = deepcopy(block.lines)
        if layout["nmap"]:
            x[
                layout["start"] + layout["ncoef"] + len(layout["sky"]) : layout["stop"]
            ] = np.asarray(info["map_corrections"][str(block.fiber)]).ravel()
        shift, use, index, dv, scale, B, Bp, gradient, curvature = problem.mapping(
            layout, x, lines=full, keys=block.keys
        )
        evaluator = layout["evaluator"]
        evaluator.extra = np.array([x[0]])
        shared, _, held = evaluate_held_out(evaluator, full)
        previous = None
        comparison = "not supplied"
        if independent_models is not None and block.fiber in independent_models:
            baseline = independent_models[block.fiber]
            old = JointProfile(
                baseline.coefficients.copy(),
                baseline.origin,
                baseline.scale,
                baseline.horder,
                {},
                baseline.chip_offsets,
                baseline.npix,
                kind=info["intrinsic_profile"],
            )
            old_info = baseline.diagnostics.get("joint_fpi", {})
            old.extra = np.array([old_info.get("fwhm_kms_at_reference", x[0])])
            if old_info and old_info.get("profile") != info["intrinsic_profile"]:
                raise ValueError(
                    "Independent profile type differs; supply matching comparator"
                )
            comparison = (
                "independent sky/FPI fit"
                if old_info
                else "airglow instrument; shared intrinsic width assumed"
            )
            previous, _, _ = evaluate_held_out(old, original)
        held_indices = np.flatnonzero(~full.train)
        position = {int(i): j for j, i in enumerate(use)}
        for j, i in enumerate(held_indices):
            item = dict(
                fiber=block.fiber,
                source="fpi" if full.source[i] else "airglow",
                key=block.keys[i],
                chip=int(full.chip[i]),
                shared=shared[j],
                comparison_type=comparison,
                independent=None if previous is None else previous[j],
            )
            if full.source[i]:
                k = position[int(i)]
                residual = shared[j]["shift_pixels"] - shift[i]
                item.update(
                    wavelength_residual_pixels=float(residual),
                    wavelength_residual_kms=float(
                        residual / ((1 + gradient[k]) * dv[k])
                    ),
                )
            rows.append(item)
    return dict(
        fibers=fibers,
        status=status,
        rows=rows,
        note="Shape fits use free validation centers; source wavelengths, width, map corrections and instrumental coefficients stay fixed. Rotated held-out pixels were excluded from training.",
    )


def plot_shared_diagnostics(
    calibration, filename, *, validation=None, independent_models=None
):
    """Plot common-source assumptions alongside fiber-dependent LSF diagnostics.

    Accepts a PDF/PNG path. Common-width equality is imposed, not an independent
    validation: the plot distinguishes it from original independent widths.
    Optional validation must come from validate_shared_calibration.
    """
    import matplotlib.pyplot as plt

    info = calibration.provenance["shared_fpi"]
    fibers = sorted(calibration.models)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    width = info["intrinsic_fwhm_kms"]
    error = info["intrinsic_error_kms"]
    axes[0, 0].axhline(width, color="black", label="Imposed common source width")
    if error is not None:
        axes[0, 0].axhspan(
            width - error,
            width + error,
            color="black",
            alpha=0.12,
            label="Formal statistical 1σ",
        )
    if independent_models:
        values = [
            (f, m.diagnostics.get("joint_fpi", {}))
            for f, m in independent_models.items()
        ]
        values = [
            (f, d) for f, d in values if d and d.get("fwhm_error_kms") is not None
        ]
        if values:
            axes[0, 0].errorbar(
                [f for f, d in values],
                [d["fwhm_kms_at_reference"] for f, d in values],
                yerr=[d["fwhm_error_kms"] for f, d in values],
                fmt=".",
                lw=0.5,
                ms=3,
                label="Earlier independent estimates",
            )
    axes[0, 0].set(
        xlabel="Fiber",
        ylabel=f'Intrinsic FWHM at {info["reference_wavelength"]:.0f} Å (km/s)',
    )
    axes[0, 0].legend(fontsize=8)
    for c in range(3):
        sigma = [
            calibration.model(f).fields(
                np.array(
                    [
                        calibration.model(f).chip_offsets[c]
                        + (calibration.model(f).npix - 1) / 2
                    ]
                )
            )[0, 0]
            for f in fibers
        ]
        axes[0, 1].plot(fibers, sigma, ".", label="abc"[c])
        corrections = [
            info["map_corrections"][str(f)][c][0]
            for f in fibers
            if str(f) in info["map_corrections"]
        ]
        cf = [f for f in fibers if str(f) in info["map_corrections"]]
        axes[1, 0].plot(cf, corrections, ".", label="abc"[c])
    axes[0, 1].set(
        xlabel="Fiber", ylabel="Instrument core σ at chip center (native pixels)"
    )
    axes[0, 1].legend()
    axes[1, 0].set(
        xlabel="Fiber", ylabel="Constant pixel-map correction (native pixels)"
    )
    axes[1, 0].legend()
    if validation is not None:
        rows = [r for r in validation["rows"] if r["source"] == "fpi"]
        axes[1, 1].scatter(
            [r["fiber"] for r in rows],
            [r["wavelength_residual_pixels"] for r in rows],
            s=8,
            alpha=0.5,
        )
        axes[1, 1].axhline(0, color="black", lw=0.6)
        axes[1, 1].set(
            xlabel="Fiber", ylabel="Held-out centroid minus common prediction (pixels)"
        )
    else:
        for source, key in [("sky", "validation"), ("FPI", "fpi_validation")]:
            x = []
            y = []
            for f in fibers:
                data = calibration.model(f).diagnostics.get(key, [])
                if data:
                    x.append(f)
                    y.append(np.median([v["reduced_chisq"] for v in data]))
            axes[1, 1].plot(x, y, ".", label=source)
        axes[1, 1].set(
            xlabel="Fiber", ylabel="Median held-out reduced χ²", yscale="log"
        )
        axes[1, 1].legend()
    fig.suptitle(
        f'Shared FPI source; separate instrumental LSFs — reference fiber {info["reference_fiber"]}\n{len(fibers)} exported fibers; {len(info["source_lines"])} common resonance wavelengths'
    )
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
