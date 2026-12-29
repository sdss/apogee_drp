"""The native LSF calibration: one Gauss-Hermite LSF model per fiber for all three chips.

This is what :func:`apogee_drp.apred.cal.lsf.build_lsf` makes by default.
For each fiber, the LSF (a Gauss-Hermite profile plus Gaussian wings, see
:class:`~apogee_drp.utils.pixel_lsf.NativePixelLSF`) has parameters that
are polynomials in detector pixel, fit jointly to emission lines on
chips a, b and c (:class:`NativeLSFCalibration.fit`).  Fibers that cannot be
fit are estimated from their neighbors and flagged.

Products (:meth:`NativeLSFCalibration.write`): the standard apLSF-a/b/c
files (LSFPARS, shape (nparam, 300), and the evaluated profiles), whose
per-chip parameter vectors are exact exports of the model, plus a
GLOBAL_LSF table with the exact model of every fiber.  The apVisit files
carry their fiber's GLOBAL_LSF row (:func:`visit_global_lsf_hdu`).

An older model in log wavelength (``coordinate="log_wavelength"``) is kept
for comparison; its per-chip exports are approximations, and their
errors are recorded.
"""

from dataclasses import dataclass, field
from pathlib import Path
import json
import os
import tempfile

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial import chebyshev as cheb
from scipy.interpolate import CubicSpline

from .calibration_lsf import (
    LOGW0,
    DLOGW,
    NativePolynomialLSF,
    load_calibration_windows,
    fit_native_polynomial,
    evaluate_held_out,
    edge_profile,
)
from .lsf_parameters import (
    check_wing_type, keep_widths_positive, pack_parameters, unpack_parameters,
)
from .apstar_lsf import evaluate_apogee_gh
from .pixel_lsf import NativePixelLSF, fit_native_pixel


class NativeLSFUnavailable(ValueError):
    """Raised by :meth:`NativeLSFCalibration.model` for a fiber with no LSF."""


# Settings shared by every fiber of one NativeLSFCalibration.fit call, set
# once per worker process (or in this process when nproc=1).
_FIBER_WORKER = {}


def _model_fwhm(model, columns, halfrange=12.0, nsample=481):
    """FWHM (native pixels) of a NativePixelLSF profile, shape (3, ncolumns)."""
    offsets = np.linspace(-halfrange, halfrange, nsample)
    out = np.full((3, len(columns)), np.nan)
    for chip in range(3):
        try:
            prof = np.asarray(
                model.native_profiles(np.asarray(columns, float), offsets, chip), float
            )
        except ValueError:
            continue
        for j, y in enumerate(prof):
            if not np.isfinite(y).all() or y.max() <= 0:
                continue
            above = np.flatnonzero(y >= y.max() / 2)
            a, b = above[0], above[-1]
            if a == 0 or b == len(y) - 1:
                continue
            half = y.max() / 2
            left = np.interp(half, [y[a - 1], y[a]], [offsets[a - 1], offsets[a]])
            right = np.interp(half, [y[b + 1], y[b]], [offsets[b + 1], offsets[b]])
            out[chip, j] = right - left
    return out


def _init_fiber_worker(settings):
    _FIBER_WORKER.clear()
    _FIBER_WORKER.update(settings)


def _windows_with_fallback(s, load):
    """Run ``load(catalog)`` with the worker's line list; if that leaves too
    few lines on a chip and a ``fallback_catalog`` was given, retry with it.

    Returns ``(result, used_fallback)``.
    """
    try:
        return load(s["line_catalog"]), False
    except ValueError as exc:
        if s.get("fallback_catalog") is None or "Too few isolated" not in str(exc):
            raise
        return load(s["fallback_catalog"]), True


def _fit_fiber_worker(task):
    """Fit one fiber (the body of NativeLSFCalibration.fit's fiber loop).

    Returns ``(fiber, model, message, exc)``: on success ``exc`` is None; on
    a ValueError, RuntimeError or LinAlgError ``model`` is None, ``message``
    is ``str(exc)`` and ``exc`` the exception.  Other exceptions propagate.
    """
    fiber, fiber_degree = task
    s = _FIBER_WORKER
    files, saved_fit, line_catalog = s["files"], s["saved_fit"], s["line_catalog"]
    horder, min_snr, halfwidth = s["horder"], s["min_snr"], s["halfwidth"]
    fpi_files = s["fpi_files"]
    try:
        if fpi_files is not None:
            from .joint_lsf import fit_joint_native, FPIDataUnavailable

            try:
                (model, lines, _), fallback = _windows_with_fallback(s, lambda cat: fit_joint_native(
                    files,
                    fpi_files,
                    fiber=fiber,
                    line_catalog=cat,
                    saved_fit=saved_fit,
                    fpi_catalog=s["fpi_catalog"],
                    degree=fiber_degree,
                    horder=horder,
                    halfwidth=halfwidth,
                    min_snr=min_snr,
                    **(s["fpi_options"] or {}),
                ))
            except (
                FPIDataUnavailable,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as exc:
                if s["fpi_fallback"] == "raise":
                    raise
                lines, fallback = _windows_with_fallback(s, lambda cat: load_calibration_windows(
                    files,
                    saved_fit,
                    fiber=fiber,
                    halfwidth=halfwidth,
                    min_snr=min_snr,
                    line_catalog=cat,
                ))
                model, lines = fit_native_pixel(
                    lines, files, fiber, degree=fiber_degree, horder=horder
                )
                validation, _, _ = evaluate_held_out(model, lines)
                model.diagnostics.update(
                    validation=validation, joint_fpi_fallback=str(exc)
                )
            model.diagnostics["input_provenance"] = lines.provenance
        else:
            lines, fallback = _windows_with_fallback(s, lambda cat: load_calibration_windows(
                files,
                saved_fit,
                fiber=fiber,
                halfwidth=halfwidth,
                min_snr=min_snr,
                line_catalog=cat,
            ))
            if s["coordinate"] == "pixel":
                # Same profile convention as the joint fit, if it set one.
                shape = {k: v for k, v in (s["fpi_options"] or {}).items()
                         if k in ("fixed_wing", "centred", "wing_type")}
                model, lines = fit_native_pixel(
                    lines, files, fiber, degree=fiber_degree, horder=horder, **shape
                )
            else:
                model = fit_native_polynomial(
                    lines, degree=fiber_degree, horder=horder
                )
            validation, _, _ = evaluate_held_out(model, lines)
            model.diagnostics.update(
                validation=validation, input_provenance=lines.provenance
            )
        model.diagnostics["line_catalog_fallback"] = bool(fallback)
        if not np.isfinite(model.coefficients).all():
            raise ValueError("Nonfinite fitted coefficients")
        return fiber, model, "OK", None
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return fiber, None, str(exc), exc


def default_line_catalog(clean=False):
    """Find the airglow line list used to fit the LSF.

    Parameters
    ----------
    clean : bool, optional
        Use ``airglow_lsf_clean.txt`` instead: the same list without the 22
        lines whose stacked profiles show blends or neighbours inside the
        fit window.  Default False.

    Returns
    -------
    path : Path
        ``data/skylines/airglow.txt`` (or the clean list) under
        ``$APOGEE_DRP_DIR`` if set, else under this package's checkout.

    Raises
    ------
    FileNotFoundError
        If neither exists.
    """
    roots = [Path(__file__).resolve().parents[3]]
    if os.environ.get("APOGEE_DRP_DIR"):
        roots.insert(0, Path(os.environ["APOGEE_DRP_DIR"]))
    for root in roots:
        path = root / "data/skylines" / ("airglow_lsf_clean.txt" if clean else "airglow.txt")
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Supply line_catalog, or set APOGEE_DRP_DIR to the DRP checkout"
    )


def shared_wing(observatory, mjd, with_type=False):
    """The fixed per-chip wing of the LSF era containing mjd.

    Parameters
    ----------
    observatory : {"apo", "lco"}
    mjd : int
        MJD of the LSF exposure.

    Returns
    -------
    wing : ndarray, shape (3, 2)
        (fraction, width in native pixels) for chips a, b, c, from
        ``data/lsf/shared_wing.json``.
    wing_type : int
        Only with ``with_type``: the era's wing profile (``"wing_type"`` in the
        file; 1 Gaussian, the default, or 2 Lorentzian, whose width is the half
        width at half maximum).

    Raises
    ------
    ValueError
        If no measured era contains mjd.
    """
    roots = [Path(__file__).resolve().parents[3]]
    if os.environ.get("APOGEE_DRP_DIR"):
        roots.insert(0, Path(os.environ["APOGEE_DRP_DIR"]))
    path = next((r / "data/lsf/shared_wing.json" for r in roots
                 if (r / "data/lsf/shared_wing.json").is_file()), None)
    if path is None:
        raise FileNotFoundError("data/lsf/shared_wing.json not found")
    eras = json.loads(path.read_text()).get(str(observatory).lower(), {})
    for era in eras.values():
        lo, hi = era["mjd"]
        if lo <= int(mjd) <= hi:
            wing = np.array(era["wing"], float)
            if with_type:
                return wing, check_wing_type(era.get("wing_type", 1))
            return wing
    raise ValueError(f"No measured shared wing for {observatory} MJD {mjd}")


def _publish_mode(path):
    """Give a file made by tempfile.mkstemp (mode 0600) the mode a plainly
    created file would have (0666 less the umask), so other accounts can read
    the published product.
    """
    mask = os.umask(0)
    os.umask(mask)
    os.chmod(path, 0o666 & ~mask)


def _atomic_fits(hdul, filename, overwrite):
    """Write an HDU list with checksums to a temporary file and rename it into
    place, so readers never see a partial file.
    """
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        hdul.writeto(temporary, overwrite=True, checksum=True)
        _publish_mode(temporary)
        if overwrite:
            os.replace(temporary, path)
        else:
            # Atomic no-clobber publication, including a competing writer.
            os.link(temporary, path)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _native_profiles(model, wavelength, centers, offsets):
    """Model LSF profiles at the given pixel centres and offsets, mapped
    through the fiber's wavelength solution onto the log-wavelength grid.
    """
    forward = CubicSpline(np.arange(len(wavelength)), np.log10(wavelength))
    q = (forward(centers) - LOGW0) / DLOGW
    left = (forward(centers[:, None] + offsets - 0.5) - LOGW0) / DLOGW
    right = (forward(centers[:, None] + offsets + 0.5) - LOGW0) / DLOGW
    return edge_profile(
        np.minimum(left, right),
        np.maximum(left, right),
        q,
        model.fields(q),
        model.horder,
        wing_type=getattr(model, "wing_type", 1),
    )


def project_native_parameters(model, wavelength, degree=3, halfwidth=16):
    """Convert a log-wavelength LSF model to a per-chip pixel parameter vector.

    Only for the older ``coordinate="log_wavelength"`` models.  Widths are
    converted with the local wavelength per pixel, and odd Hermite terms
    change sign where wavelength decreases with pixel.  This is an
    approximation, not a new fit; its accuracy is measured by comparing
    dense profiles.

    Parameters
    ----------
    model : NativePolynomialLSF
        The fiber's model.
    wavelength : array-like, shape (npix,)
        Wavelengths of the chip's pixels for this fiber, all positive.
    degree : int, optional
        Polynomial degree in pixel of the output.  Default 3.
    halfwidth : int, optional
        Half width in pixels of the profiles compared.  Default 16.

    Returns
    -------
    packed : ndarray
        Parameter vector in the apLSF layout
        (:func:`~apogee_drp.utils.lsf_parameters.pack_parameters`).
    max_error : float
        Largest relative profile error of the projection.

    Raises
    ------
    ValueError
        If the wavelengths are invalid.
    """
    wave = np.asarray(wavelength, float)
    if wave.ndim != 1 or not np.isfinite(wave).all() or np.any(wave <= 0):
        raise ValueError("Invalid native wavelength array")
    delta = np.diff(wave)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Native wavelengths must be strictly monotonic")
    n = len(wave)
    origin, scale = (n - 1) / 2, max((n - 1) / 2, 1)
    centers = np.linspace(0, n - 1, 160)
    forward = CubicSpline(np.arange(n), np.log10(wave))
    slope = forward(centers, 1) / DLOGW
    f = model.fields((forward(centers) - LOGW0) / DLOGW)
    local = np.zeros((model.horder + 3, len(centers)))
    local[0] = f[0] / abs(slope)
    for m in range(3, model.horder + 1):
        local[m] = f[m - 2] * np.sign(slope) ** m
    local[-2] = f[-2]
    local[-1] = f[-1] / abs(slope)
    coefficients = cheb.chebfit((centers - origin) / scale, local.T, degree).T
    power = np.zeros_like(coefficients)
    for i, row in enumerate(coefficients):
        converted = cheb.cheb2poly(row)
        power[i, : len(converted)] = converted
    power /= scale ** np.arange(degree + 1)[None, :]
    orders = np.array([np.flatnonzero(row)[-1] if np.any(row) else 0 for row in power])
    packed = pack_parameters(
        dict(
            binsize=1.0,
            Xoffset=-origin,
            Horder=model.horder,
            Porder=orders[:-2],
            GHcoefs=power[:-2],
            Wproftype=int(getattr(model, "wing_type", 1)),
            nWpar=2,
            WPorder=orders[-2:],
            Wcoefs=power[-2:],
        )
    )
    test = np.linspace(0.37, n - 1 - 0.37, 257)
    offsets = np.arange(-halfwidth, halfwidth + 1)
    reference = _native_profiles(model, wave, test, offsets)
    approximation = evaluate_apogee_gh(offsets, test, packed)
    rel = np.max(abs(approximation - reference), axis=1) / np.max(reference, axis=1)
    return packed, float(rel.max())


def _doppler_safe(packed, error, npix, offsets):
    """Keep a packed LSF's widths positive just past the chip ends.

    Applies :func:`~apogee_drp.utils.lsf_parameters.keep_widths_positive`;
    an unchanged vector is returned as it is. If a width is refitted, the
    returned error includes the largest relative change of the on-chip
    profile, so the projection tolerance also bounds the refit.
    """
    safe, change = keep_widths_positive(unpack_parameters(packed), npix)
    if change == 0.0:
        return packed, error
    safe = pack_parameters(safe)
    centers = np.linspace(0.37, npix - 1 - 0.37, 257)
    before = evaluate_apogee_gh(offsets, centers, packed)
    after = evaluate_apogee_gh(offsets, centers, safe)
    rel = np.max(np.abs(after - before), axis=1) / np.max(np.abs(before), axis=1)
    return safe, max(error, float(rel.max()))


@dataclass
class NativeLSFCalibration:
    """The native LSF calibration of all fibers of one LSF exposure.

    Make one with :meth:`fit`, or read one with :meth:`read`; get a fiber's
    model with :meth:`model`; write the apLSF products with :meth:`write`.
    Fiber IDs are 1-300; the array row of a fiber is 300 - fiber ID.

    Attributes
    ----------
    models : dict of int to NativePixelLSF
        Model of each fiber that has one, measured or estimated.
        Estimated ("filled") models have ``diagnostics["filled"]`` True
        and record the donor fibers, method and the original failure.
    status : dict of int to str
        ``"OK"`` or the reason the fit failed, per fiber tried.
    provenance : dict
        Input files, degree, Hermite order, coordinate, per-fiber degree
        overrides, fiber mapping.

    Examples
    --------
    >>> cal = NativeLSFCalibration.fit(ap1d_files)            # doctest: +SKIP
    >>> cal.filled_fibers                                    # doctest: +SKIP
    [14, 151]
    >>> lsf = cal.model(150)                                 # doctest: +SKIP
    >>> cal.write(ap1d_files, lsf_files)                     # doctest: +SKIP
    >>> cal = NativeLSFCalibration.read("apLSF-a-61377005.fits")  # doctest: +SKIP
    """

    models: dict
    status: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        files,
        *,
        saved_fit=None,
        line_catalog=None,
        fallback_catalog=None,
        fibers=None,
        degree=3,
        horder=6,
        min_snr=15.0,
        halfwidth=16,
        on_error="record",
        logger=None,
        coordinate="pixel",
        degree_overrides=None,
        fill_missing=None,
        fill_method="local_linear",
        fill_neighbors=5,
        check_filled_peaks=True,
        sigma_options=None,
        fpi_files=None,
        fpi_catalog=None,
        fpi_options=None,
        fpi_fallback="airglow",
        fpi_shared=False,
        nproc=1,
        width_outlier_threshold=0.25,
    ):
        """Fit the LSF of each fiber from the ap1D files of an LSF exposure.

        For each fiber:

        1. Find the lines of the line catalog with S/N >= ``min_snr`` on the
           three chips and cut windows of +-``halfwidth`` pixels around them
           (:func:`~apogee_drp.utils.calibration_lsf.load_calibration_windows`).
        2. Fit the Gauss-Hermite model, with each parameter a polynomial in
           pixel shared by the three chips
           (:func:`~apogee_drp.utils.pixel_lsf.fit_native_pixel`), and check
           it on held-out lines.
        3. On failure, record the reason in ``status`` (or raise with
           ``on_error="raise"``).

        Then, for pixel models (unless ``fill_missing=False``), fibers whose
        width departs from their neighbors' by more than
        ``width_outlier_threshold`` are rejected
        (:meth:`reject_width_outliers`), and failed and rejected fibers are
        estimated from measured neighbors (:meth:`fill_missing`).  With
        ``check_filled_peaks``, a failed fiber's estimate has its sigma
        refined against the fiber's own lines; a rejected fiber's lines are
        not trusted, so its estimate is kept as is.

        Parameters
        ----------
        files : sequence of str
            The three ap1D files (chips a, b, c), wavelength calibrated.
        saved_fit : str or array, optional, keyword-only
            IDL line-fit structure (.sav file or its ``linestr``), for
            comparison; replaces the line catalog.
        line_catalog : str, Path or Table, optional, keyword-only
            Lines to use.  Default :func:`default_line_catalog`.
        fallback_catalog : str, Path or Table, optional, keyword-only
            Second line list for fibers where ``line_catalog`` leaves too few
            isolated lines on a chip (for example the full list behind the
            clean one).  Each model records ``line_catalog_fallback`` in its
            diagnostics.  Default None (no fallback).
        fibers : sequence of int, optional, keyword-only
            Fiber IDs to fit (1-300).  Default all.
        degree : int, optional, keyword-only
            Polynomial degree in pixel of each parameter.  Default 3.
        horder : int, optional, keyword-only
            Highest Hermite order.  Default 6.
        min_snr : float, optional, keyword-only
            Minimum line S/N.  Default 15.
        halfwidth : int, optional, keyword-only
            Half width of the line windows in pixels.  Default 16.
        on_error : {"record", "raise"}, optional, keyword-only
            What to do when a fiber fails.  Default ``"record"``.
        logger : logging.Logger, optional, keyword-only
            Logs each fiber's status.
        coordinate : {"pixel", "log_wavelength"}, optional, keyword-only
            Model coordinate.  Default ``"pixel"``.
        degree_overrides : dict of int to int, optional, keyword-only
            Polynomial degree for particular fibers.
        fill_missing : bool, optional, keyword-only
            Estimate failed fibers.  Default: True for pixel models.
        fill_method : str, optional, keyword-only
            Estimation method, see :meth:`fill_missing`.  Default
            ``"local_linear"``.
        fill_neighbors : int, optional, keyword-only
            Neighbors used for filling.  Default 5.
        check_filled_peaks : bool, optional, keyword-only
            Refine filled fibers' sigma against their own lines.  Default
            True.
        sigma_options : dict, optional, keyword-only
            Options for that refinement
            (:func:`~apogee_drp.utils.sigma_refinement.refine_sigma`).
        fpi_files : sequence of str, optional, keyword-only
            The three ap1D files of an FPI exposure.  Adds the etalon peaks
            to each fiber's fit, modeled as the instrumental LSF convolved
            with the etalon's own line profile
            (:func:`~apogee_drp.utils.joint_lsf.fit_joint_native`).  The
            exported coefficients are still the instrumental LSF.  Pixel
            models only.  Default None (airglow lines only).
        fpi_catalog : str, Path or Table, optional, keyword-only
            FPI fiducial wavelengths (APO or LCO).
        fpi_options : dict, optional, keyword-only
            Options of the joint fit, e.g. the etalon line shape and peak
            selection.
        width_outlier_threshold : float or None, optional, keyword-only
            Pixel models with filling: reject a fiber whose FWHM differs
            from the median of its measured neighbors by more than this
            fraction in any chip, e.g. a sky fiber with a star in it.
            None turns the check off.  Default 0.25.
        fpi_fallback : {"airglow", "raise"}, optional, keyword-only
            When the joint fit of a fiber fails: fall back to an
            airglow-only fit, flagged in the diagnostics, or raise.
            Default ``"airglow"``.
        fpi_shared : bool, optional, keyword-only
            Fit one etalon line width and common FPI wavelengths for all
            fibers together (:func:`~apogee_drp.utils.ensemble_lsf.fit_shared_native`)
            instead of per fiber.  Needs ``fpi_files``, pixel models, one
            degree and a line catalog.  Default False.
        nproc : int, optional, keyword-only
            Number of processes for the per-fiber fits (step 1-3), which are
            independent.  The result is the same as the serial fit (1, the
            default).  Not used with ``fpi_shared``, which has its own
            workers.

        Returns
        -------
        calibration : NativeLSFCalibration

        Raises
        ------
        ValueError
            If not 3 files, or an invalid argument.
        RuntimeError
            If no fiber could be fit, or a fiber failed with
            ``on_error="raise"``.
        """
        if fpi_fallback not in ("airglow", "raise"):
            raise ValueError("fpi_fallback must be airglow or raise")
        if fpi_files is not None and coordinate != "pixel":
            raise ValueError("Joint FPI calibration requires native pixel coordinates")
        if fpi_files is not None and len(fpi_files) != 3:
            raise ValueError("Supply three FPI files")
        if coordinate not in ("pixel", "log_wavelength"):
            raise ValueError("coordinate must be pixel or log_wavelength")
        if len(files) != 3 or on_error not in ("record", "raise"):
            raise ValueError("Supply three ap1D files and on_error='record' or 'raise'")
        fibers = list(range(1, 301)) if fibers is None else [int(f) for f in fibers]
        if (
            not fibers
            or len(set(fibers)) != len(fibers)
            or any(f < 1 or f > 300 for f in fibers)
        ):
            raise ValueError("fibers must be unique IDs in 1..300")
        if saved_fit is None:
            line_catalog = (
                default_line_catalog() if line_catalog is None else line_catalog
            )
            if isinstance(line_catalog, (str, Path)):
                line_catalog = Table.read(line_catalog, format="ascii.commented_header")
            if isinstance(fallback_catalog, (str, Path)):
                fallback_catalog = Table.read(fallback_catalog, format="ascii.commented_header")
        elif isinstance(saved_fit, (str, Path)):
            from scipy.io import readsav

            saved_fit = readsav(saved_fit, python_dict=True)["linestr"]
        overrides = {} if degree_overrides is None else dict(degree_overrides)
        degree_overrides = {}
        for fiber_id, value in overrides.items():
            if (
                int(fiber_id) != float(fiber_id)
                or not 1 <= int(fiber_id) <= 300
                or int(value) != value
                or value < 0
            ):
                raise ValueError("Invalid per-fiber polynomial degree override")
            degree_overrides[int(fiber_id)] = int(value)
        if fpi_shared:
            if fpi_files is None:
                raise ValueError("fpi_shared requires FPI spectra")
            if coordinate != "pixel" or degree_overrides or saved_fit is not None:
                raise ValueError(
                    "Shared FPI fitting requires pixel coordinates, one degree, and a line catalog"
                )
            from .ensemble_lsf import fit_shared_native

            options = dict(fpi_options or {})
            if not options.pop("fit_intrinsic", True):
                raise ValueError(
                    "Shared source fitting estimates the common width; omit fit_intrinsic=False"
                )
            result = fit_shared_native(
                files,
                fpi_files,
                fibers=fibers,
                line_catalog=line_catalog,
                fpi_catalog=fpi_catalog,
                degree=degree,
                horder=horder,
                min_snr=min_snr,
                halfwidth=halfwidth,
                on_error=on_error,
                logger=logger,
                **options,
            )
            if fill_missing is None or fill_missing:
                settings = dict(
                    line_catalog=line_catalog, min_snr=min_snr, halfwidth=halfwidth
                )
                settings.update(sigma_options or {})
                result._fill_width_outliers(
                    width_outlier_threshold, fill_method, fill_neighbors, files
                )
                result.fill_missing(
                    [f for f in fibers if f not in result.models],
                    method=fill_method,
                    neighbors=fill_neighbors,
                    files=files,
                    check_peaks=check_filled_peaks,
                    sigma_options=settings,
                )
            return result
        models, status = {}, {}
        settings = dict(
            files=files,
            saved_fit=saved_fit,
            line_catalog=line_catalog,
            fallback_catalog=fallback_catalog,
            horder=horder,
            min_snr=min_snr,
            halfwidth=halfwidth,
            coordinate=coordinate,
            fpi_files=fpi_files,
            fpi_catalog=fpi_catalog,
            fpi_options=fpi_options,
            fpi_fallback=fpi_fallback,
        )
        tasks = [(fiber, degree_overrides.get(fiber, degree)) for fiber in fibers]
        nproc = 1 if nproc is None else int(nproc)
        if nproc < 1:
            raise ValueError("nproc must be at least 1")
        if nproc == 1 or len(tasks) == 1:
            _init_fiber_worker(settings)
            results = map(_fit_fiber_worker, tasks)
            pool = None
        else:
            import multiprocessing

            pool = multiprocessing.Pool(
                min(nproc, len(tasks)),
                initializer=_init_fiber_worker,
                initargs=(settings,),
            )
            # imap keeps fiber order, so the result is the same as the serial loop.
            results = pool.imap(_fit_fiber_worker, tasks)
        try:
            for fiber, model, message, exc in results:
                if exc is not None:
                    if on_error == "raise":
                        raise RuntimeError(f"Native LSF fiber {fiber}: {exc}") from exc
                    status[fiber] = message
                else:
                    models[fiber] = model
                    status[fiber] = "OK"
                if logger:
                    logger.info("Native LSF fiber %s: %s", fiber, status[fiber])
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
            _FIBER_WORKER.clear()
        if not models:
            raise RuntimeError("No successful native LSF fibers; " + str(status))
        result = cls(
            models,
            status,
            dict(
                files=[str(f) for f in files],
                fpi_files=None if fpi_files is None else [str(f) for f in fpi_files],
                degree=degree,
                horder=horder,
                coordinate=coordinate,
                degree_overrides=degree_overrides,
                fiber_mapping="row=300-fiber",
            ),
        )
        should_fill = (
            coordinate == "pixel" if fill_missing is None else bool(fill_missing)
        )
        if should_fill:
            sigma_settings=dict(line_catalog=line_catalog,saved_fit=saved_fit,
                                min_snr=min_snr,halfwidth=halfwidth)
            if sigma_options:sigma_settings.update(sigma_options)
            result._fill_width_outliers(
                width_outlier_threshold, fill_method, fill_neighbors, files
            )
            result.fill_missing(
                [f for f in fibers if f not in models],
                method=fill_method,
                neighbors=fill_neighbors,
                files=files,
                check_peaks=check_filled_peaks,
                sigma_options=sigma_settings,
            )
        return result

    def _fill_width_outliers(self, threshold, method, neighbors, files):
        """fit(): reject width outliers and fill them without the peak check."""
        if threshold is None:
            return
        if not all(isinstance(m, NativePixelLSF) for m in self.models.values()):
            return
        rejected = self.reject_width_outliers(threshold, neighbors=neighbors)
        if rejected:
            self.fill_missing(
                rejected, method=method, neighbors=neighbors, files=files,
                check_peaks=False,
            )

    def reject_width_outliers(self, threshold=0.25, *, neighbors=5,
                              columns=np.arange(100, 2000, 100)):
        """Remove measured fibers whose width departs from their neighbors'.

        For each measured (not filled) fiber, the FWHM of its profile is
        evaluated on each chip at ``columns`` and compared with the median
        of the ``neighbors`` nearest measured fibers on each side.  A fiber
        that differs by more than ``threshold`` (a fraction) at any column
        is removed from ``models`` and its status set to ``WIDTH_OUTLIER``
        with the deviation, so that :meth:`fill_missing` can replace it.
        This catches fits that succeed on contaminated data, e.g. a sky
        fiber with a star in it.

        Parameters
        ----------
        threshold : float, optional
            Largest accepted fractional difference.  Default 0.25.
        neighbors : int, optional, keyword-only
            Measured fibers on each side forming the reference.  Default 5.
        columns : array of int, optional, keyword-only
            Detector columns where the FWHM is evaluated.

        Returns
        -------
        rejected : list of int
            The fibers removed.
        """
        if not threshold > 0:
            raise ValueError("threshold must be positive")
        measured = sorted(
            f for f, m in self.models.items()
            if isinstance(m, NativePixelLSF) and not m.diagnostics.get("filled", False)
        )
        if len(measured) < 3:
            return []
        fwhm = np.array([_model_fwhm(self.models[f], columns) for f in measured])
        rejected, deviation = [], {}
        for i, fiber in enumerate(measured):
            lo, hi = max(0, i - neighbors), min(len(measured), i + neighbors + 1)
            others = [j for j in range(lo, hi) if j != i]
            reference = np.nanmedian(fwhm[others], axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                dev = np.abs(fwhm[i] / reference - 1)
            worst = np.nanmax(dev) if np.isfinite(dev).any() else np.inf
            if not worst <= threshold:
                rejected.append(fiber)
                chip = "abc"[int(np.nanargmax(np.nanmax(dev, axis=1)))] if np.isfinite(dev).any() else "?"
                deviation[fiber] = (chip, worst)
        for fiber in rejected:
            chip, worst = deviation[fiber]
            del self.models[fiber]
            self.status[fiber] = (
                f"WIDTH_OUTLIER (chip {chip}, {100 * worst:.0f}% from neighbors)"
            )
        self.provenance["width_outliers"] = dict(
            threshold=float(threshold), neighbors=int(neighbors),
            rejected={int(f): self.status[f] for f in rejected},
        )
        return rejected

    @property
    def filled_fibers(self):
        """Physical fiber IDs estimated from measured neighbors."""
        return sorted(
            f for f, m in self.models.items() if m.diagnostics.get("filled", False)
        )

    def fill_missing(
        self, targets=None, *, method="local_linear", neighbors=5, degree=1, files=None,
        check_peaks=True, sigma_options=None
    ):
        """Estimate failed fibers, preserving provenance and all measured models.

        The default fits a local line to coefficient variation over five nearby
        measured fibers. Stored polynomials are first put on a common pixel
        basis. 'linear' instead interpolates between the nearest bracketing pair;
        'nearest' copies one fiber. 'polynomial' uses the specified local degree.
        Edges use the nearest donor rather than extrapolating. Filled fibers
        never become donors, including across repeated calls. Only missing
        targets are modified. With files supplied, valid measured chip geometry
        is used; invalid/unavailable geometry is estimated from the donors.

        By default all absent fibers are filled when this method is explicitly
        called. fit() passes only the failed requested fibers, so a subset fit
        does not silently create unrequested fibers. Failed fallback attempts
        raise instead of assigning an invalid profile.

        Parameters
        ----------
        targets : sequence of int, optional
            Fiber IDs to fill (those that already have a model are
            skipped).  Default all 300.
        method : {"local_linear", "linear", "nearest", "polynomial"}, optional, keyword-only
            See above.  Default ``"local_linear"``.
        neighbors : int, optional, keyword-only
            Measured fibers used for ``local_linear`` and ``polynomial``.
            Default 5.
        degree : int, optional, keyword-only
            Degree in fiber number for ``polynomial``.  Default 1.
        files : sequence of str, optional, keyword-only
            The three ap1D files: use the fiber's own chip positions and,
            with ``check_peaks``, its lines.
        check_peaks : bool, optional, keyword-only
            Run :meth:`check_filled_peaks` afterwards (needs ``files``).
            Default True.
        sigma_options : dict, optional, keyword-only
            Passed to :meth:`check_filled_peaks` and
            :func:`~apogee_drp.utils.sigma_refinement.refine_sigma`.

        Returns
        -------
        self : NativeLSFCalibration
            Changed in place.

        Raises
        ------
        ValueError
            For invalid arguments or no measured fibers.
        TypeError
            If the models are not pixel models.
        NativeLSFUnavailable
            If a fiber cannot be estimated.
        """
        from .fiber_lsf import interpolate_fiber_model

        if method not in ("nearest", "linear", "local_linear", "polynomial"):
            raise ValueError("Unknown fiber filling method")
        if (
            int(neighbors) != neighbors
            or neighbors < 1
            or int(degree) != degree
            or degree < 0
        ):
            raise ValueError("Invalid fiber filling neighbor count or degree")
        targets = list(range(1, 301)) if targets is None else [int(f) for f in targets]
        if any(not 1 <= f <= 300 for f in targets):
            raise ValueError("Fiber targets must be in 1..300")
        targets = sorted(set(f for f in targets if f not in self.models))
        if not targets:
            return self
        donors = {
            f: m
            for f, m in self.models.items()
            if not m.diagnostics.get("filled", False)
        }
        if not donors:
            raise ValueError("No measured LSFs available to fill missing fibers")
        if not all(isinstance(m, NativePixelLSF) for m in donors.values()):
            raise TypeError("Fiber filling requires native pixel models")
        inputs = files if files is not None else self.provenance.get("files", [])
        geometry = {}
        if len(inputs) == 3 and all(Path(p).is_file() for p in inputs):
            for target in targets:
                offsets = []
                try:
                    for path in inputs:
                        with fits.open(path) as h:
                            wave = np.asarray(h[4].data[300 - target], float)
                            if (
                                not np.isfinite(wave).all()
                                or np.any(wave <= 0)
                                or not (
                                    np.all(np.diff(wave) > 0)
                                    or np.all(np.diff(wave) < 0)
                                )
                            ):
                                raise ValueError("Invalid target wavelength solution")
                            coeff = np.asarray(h[5].data)
                            value = (
                                coeff[0, 300 - target]
                                if coeff.shape == (14, 300)
                                else coeff[300 - target, 0]
                            )
                            if not np.isfinite(value):
                                raise ValueError("Invalid chip offset")
                            offsets.append(float(value))
                    geometry[target] = np.array(offsets)
                except (ValueError, IndexError, KeyError):
                    pass
        staged = {}
        for target in targets:
            failure = self.status.get(target, "not fitted")
            attempted = []
            for candidate in dict.fromkeys([method, "linear", "nearest"]):
                try:
                    model = interpolate_fiber_model(
                        donors,
                        target,
                        candidate,
                        neighbors,
                        degree,
                        chip_offsets=geometry.get(target),
                        original_failure=failure,
                    )
                    if attempted:
                        model.diagnostics["fill_fallback_reasons"] = attempted
                    staged[target] = model
                    break
                except ValueError as exc:
                    attempted.append(str(exc))
            if target not in staged:
                raise NativeLSFUnavailable(
                    f"Could not fill fiber {target}: {attempted}"
                )
        self.models.update(staged)
        for target, model in staged.items():
            self.status[target] = "FILLED_" + model.diagnostics["fill_method"].upper()
        self.provenance["fiber_filling"] = dict(
            method=method,
            neighbors=neighbors,
            degree=degree,
            targets=targets,
            measured_donors_only=True,
        )
        if check_peaks and len(inputs)==3 and all(Path(p).is_file() for p in inputs):
            self.check_filled_peaks(inputs,targets=list(staged),**(sigma_options or {}))
        return self

    def check_filled_peaks(self, files, targets=None, *, line_catalog=None,
                           saved_fit=None, min_snr=15., halfwidth=16,
                           force=False, diagnostic_directory=None, **refinement_options):
        """Check estimated fibers against their own peaks and refine sigma only.

        Available clean peaks are used even when fewer than six occur on a chip.
        Sigma's existing polynomial is constrained by training lines; held-out
        lines and physical full-detector bounds gate acceptance. Hermite terms
        and wing parameters remain neighbor estimates. Missing flux, bad line
        selection or failed validation retain the original model and explicit
        status. Both attempted and accepted corrections are stored in each
        model's diagnostics. Repeated checks are a no-op unless force=True.

        Set diagnostic_directory to save per-fiber sigma and peak-fit PDFs.

        This runs automatically after filling when fit/fill_missing have access
        to the native files. Use check_filled_peaks=False in fit(), or
        check_peaks=False in fill_missing(), to retain a purely neighbor-based
        calibration. The calibration remains marked filled even after sigma is
        constrained by data, because its other LSF fields are still estimated.

        Parameters
        ----------
        files : sequence of str
            The three ap1D files.
        targets : sequence of int, optional
            Fiber IDs to check.  Default all filled fibers.
        line_catalog : str, Path or Table, optional, keyword-only
            Line list.  Default :func:`default_line_catalog`.
        saved_fit : str or array, optional, keyword-only
            IDL line-fit structure instead of the line list.
        min_snr : float, optional, keyword-only
            Minimum line S/N.  Default 15.
        halfwidth : int, optional, keyword-only
            Half width of the line windows.  Default 16.
        force : bool, optional, keyword-only
            Check again fibers already checked.  Default False.
        diagnostic_directory : str or Path, optional, keyword-only
            Write per-fiber diagnostic PDFs here.
        **refinement_options
            Passed to
            :func:`~apogee_drp.utils.sigma_refinement.refine_sigma`.

        Returns
        -------
        self : NativeLSFCalibration
            Changed in place; results are in each model's
            ``diagnostics``.
        """
        from copy import deepcopy
        from .calibration_lsf import BAD_BITS
        from .pixel_lsf import pixel_line_windows
        from .sigma_refinement import refine_sigma
        if len(files)!=3 or not all(Path(p).is_file() for p in files):
            raise ValueError("Supply three existing native ap1D files")
        targets=self.filled_fibers if targets is None else [int(f) for f in targets]
        if saved_fit is None and line_catalog is None:line_catalog=default_line_catalog()
        for fiber in targets:
            original=self.model(fiber)
            if not original.diagnostics.get("filled",False):
                continue
            if original.diagnostics.get("sigma_refinement") and not force:
                continue
            availability=[]
            for path in files:
                with fits.open(path) as h:
                    flux=np.array(h[1].data[300-fiber],float)
                    error=np.array(h[2].data[300-fiber],float)
                    mask=np.array(h[3].data[300-fiber],np.uint32)
                good=np.isfinite(flux)&np.isfinite(error)&(error>0)&(error<1e5)&((mask&BAD_BITS)==0)
                availability.append(dict(good_pixels=int(good.sum()),
                    nonzero_usable_pixels=int(np.count_nonzero(flux[good]))))
            result=deepcopy(original)
            if not any(a['nonzero_usable_pixels'] for a in availability):
                info=dict(status="NO_USABLE_DATA",accepted=False,availability=availability)
                result.diagnostics['sigma_refinement']=info
                result.diagnostics['sigma_data_constrained']=False
            else:
                try:
                    lines=load_calibration_windows(files,saved_fit,fiber=fiber,
                        halfwidth=halfwidth,min_snr=min_snr,line_catalog=line_catalog,
                        min_lines_per_chip=0)
                    pixel,_,_=pixel_line_windows(lines,files,fiber,chip_offsets=original.chip_offsets)
                    result,info=refine_sigma(original,pixel,**refinement_options)
                    info['availability']=availability
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                    info=dict(status="PEAK_CHECK_FAILED",accepted=False,reason=str(exc),availability=availability)
                    result.diagnostics['sigma_refinement']=info
                    result.diagnostics['sigma_data_constrained']=False
            info['input_files']=[str(p) for p in files]
            self.models[fiber]=result
        self.provenance['filled_sigma_checks']=dict(targets=targets,fields=['sigma'],
            input_files=[str(p) for p in files])
        if diagnostic_directory is not None:
            self.plot_filled_peaks(files, diagnostic_directory, targets=targets,
                line_catalog=line_catalog, saved_fit=saved_fit,
                min_snr=min_snr, halfwidth=halfwidth)
        return self

    def plot_diagnostics(self, output):
        """Save a run-wide PDF of status, peak residuals and native LSF maps.

        Includes all attempted fibers, validation coverage, sigma and shape
        fields versus fiber and detector position. Can be called after reading
        a saved native-pixel calibration; requires matplotlib, no raw data.
        Returns the output path and does not modify calibration models.

        Parameters
        ----------
        output : str or Path
            PDF file to write.

        Returns
        -------
        output : Path
            The PDF written (see
            :func:`~apogee_drp.utils.lsf_diagnostics.plot_calibration`).
        """
        from .lsf_diagnostics import plot_calibration
        return plot_calibration(self, output)

    def plot_filled_peaks(self, files, output_directory, targets=None, *,
                          line_catalog=None, saved_fit=None, min_snr=15., halfwidth=16):
        """Save one multipage diagnostic PDF per filled fiber and return paths.

        Each PDF shows original/adopted sigma versus native detector pixel,
        locations of training and held-out peaks, and data/model overlays for
        every usable peak. Rejected candidate widths are identified separately.
        No-data fibers receive an explicit status page. Calibration models are
        not modified. Requires matplotlib only when called.

        Parameters
        ----------
        files : sequence of str
            The three ap1D files.
        output_directory : str or Path
            Directory for the PDFs.
        targets : sequence of int, optional
            Fiber IDs.  Default all filled fibers.
        line_catalog : str, Path or Table, optional, keyword-only
            Line list.  Default :func:`default_line_catalog`.
        saved_fit : str or array, optional, keyword-only
            IDL line-fit structure instead of the line list.
        min_snr : float, optional, keyword-only
            Minimum line S/N.  Default 15.
        halfwidth : int, optional, keyword-only
            Half width of the line windows.  Default 16.

        Returns
        -------
        outputs : list of Path
            The PDFs written.
        """
        from .pixel_lsf import pixel_line_windows
        from .lsf_diagnostics import plot_sigma_check
        if saved_fit is None and line_catalog is None:
            line_catalog = default_line_catalog()
        targets = self.filled_fibers if targets is None else targets
        outputs = []
        for fiber in targets:
            model = self.model(fiber)
            lines = None
            if model.diagnostics.get('sigma_refinement', {}).get('status') != 'NO_USABLE_DATA':
                try:
                    raw = load_calibration_windows(files, saved_fit, fiber=fiber,
                        halfwidth=halfwidth, min_snr=min_snr, line_catalog=line_catalog,
                        min_lines_per_chip=0)
                    lines, _, _ = pixel_line_windows(raw, files, fiber,
                        chip_offsets=model.chip_offsets)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    lines = None
            outputs.append(plot_sigma_check(model, lines,
                Path(output_directory) / f'lsf-fiber-{fiber:03d}.pdf'))
        return outputs

    def model(self, fiber):
        """Return the LSF model of one fiber.

        Parameters
        ----------
        fiber : int
            Fiber ID, 1-300.

        Returns
        -------
        model : NativePixelLSF or NativePolynomialLSF
            Measured, or estimated (``model.diagnostics["filled"]`` True).

        Raises
        ------
        NativeLSFUnavailable
            If the fiber has no model.
        """
        fiber = int(fiber)
        if fiber not in self.models:
            raise NativeLSFUnavailable(
                f"No global native LSF for fiber {fiber}: {self.status.get(fiber,'not fitted')}"
            )
        return self.models[fiber]

    def global_hdu(self, fibers=None):
        """Make the GLOBAL_LSF table HDU with the exact models.

        Parameters
        ----------
        fibers : sequence of int, optional
            Fiber IDs to include.  Default all fibers with a model.

        Returns
        -------
        hdu : astropy.io.fits.BinTableHDU
            One row per fiber: FIBER, HORDER, NFIELD, NCOEF, ORIGIN and
            SCALE (pixel normalization of the polynomials), COEFFICIENTS,
            DIAGNOSTICS (JSON, including fill provenance) and, for pixel
            models, CHIP_OFFSETS and NPIX.  Header: LSFVER (2 pixel, 1
            log-wavelength), LSFFILL and SIGREFIN (any fiber filled or
            sigma-refined) and the coordinate convention.

        Raises
        ------
        ValueError
            If the calibration has no models.
        """
        selected = sorted(self.models) if fibers is None else list(fibers)
        if not selected:
            if not self.models:
                raise ValueError(
                    "Cannot serialize an empty calibration without a coordinate template"
                )
            template = self.global_hdu([next(iter(self.models))])
            template.data = template.data[:0].copy()
            template.header["LSFFILL"] = False
            template.header["SIGREFIN"] = False
            template.header["JNTFPI"] = False
            template.header["FPIWARN"] = False
            return template
        stored_size = max(self.model(f).coefficients.size for f in selected)
        rows = []
        for fiber in selected:
            m = self.model(fiber)
            rows.append(
                (
                    fiber,
                    m.horder,
                    m.coefficients.shape[0],
                    m.coefficients.shape[1],
                    m.origin,
                    m.scale,
                    np.pad(
                        m.coefficients.ravel(), (0, stored_size - m.coefficients.size)
                    ),
                    json.dumps(m.diagnostics),
                )
            )
        table = Table(
            rows=rows,
            names=[
                "FIBER",
                "HORDER",
                "NFIELD",
                "NCOEF",
                "ORIGIN",
                "SCALE",
                "COEFFICIENTS",
                "DIAGNOSTICS",
            ],
        )
        pixel = all(isinstance(self.model(f), NativePixelLSF) for f in selected)
        if any(isinstance(self.model(f), NativePixelLSF) for f in selected) != pixel:
            raise ValueError(
                "Do not mix native pixel and wavelength models in one calibration"
            )
        if pixel:
            table["CHIP_OFFSETS"] = np.array(
                [self.model(f).chip_offsets for f in selected]
            )
            table["NPIX"] = np.array([self.model(f).npix for f in selected])
            # Option-A centring and a fixed per-chip wing are model-wide choices.
            centred = {bool(getattr(self.model(f), "centred", False)) for f in selected}
            if len(centred) != 1:
                raise ValueError("All fibers must use the same LSF centring")
            wings = [getattr(self.model(f), "fixed_wing", None) for f in selected]
            if any(w is not None for w in wings):
                if any(w is None for w in wings):
                    raise ValueError("Either every fiber or none has a fixed wing")
                table["FIXED_WING"] = np.array([np.asarray(w, float) for w in wings])
            wtypes = {int(getattr(self.model(f), "wing_type", 1)) for f in selected}
            if len(wtypes) != 1:
                raise ValueError("All fibers must use the same wing profile type")
            wing_type = wtypes.pop()
        # Daily width updates (ChipAdjustedLSF): COEFFICIENTS hold the
        # reference model and CHIP_SIGMA_OFFSETS the per-chip sigma correction
        # [a_k, b_k] (native pixels) added to it; see joint_lsf.adjusted_width_lsf.
        from .joint_lsf import ChipAdjustedLSF, ChipScaledLSF
        updated = [isinstance(self.model(f), ChipScaledLSF) for f in selected]
        wing_follow = None
        if any(updated):
            if not all(isinstance(self.model(f), ChipAdjustedLSF) for f in selected):
                raise ValueError(
                    "GLOBAL_LSF stores only additive per-chip updates, for every fiber"
                )
            offsets = np.zeros((len(selected), 3, 2))
            for i, f in enumerate(selected):
                c = self.model(f).chip_coefficients
                offsets[i, :, : c.shape[1]] = c
            table["CHIP_SIGMA_OFFSETS"] = offsets
            follow = {bool(self.model(f).scale_wing) for f in selected}
            if len(follow) != 1:
                raise ValueError("All fibers must use the same wing rule")
            wing_follow = follow.pop()
        hdu = fits.BinTableHDU(table, name="GLOBAL_LSF")
        hdu.header["LSFUPD"] = (
            "CHIP_ADDITIVE" if any(updated) else "NONE",
            "Per-chip sigma update of the reference model",
        )
        if wing_follow is not None:
            hdu.header["WINGFOLW"] = (wing_follow, "Wing sigma follows core change")
        hdu.header["LSFVER"] = 2 if pixel else 1
        if pixel:
            hdu.header["LSFCENT"] = (
                "GAUSSIAN" if centred.pop() else "H1ZERO",
                "Profile centre convention",
            )
            hdu.header["FIXWING"] = ("FIXED_WING" in table.colnames, "Wing fixed per chip")
            hdu.header["WINGTYPE"] = (wing_type, "Wing profile: 1 Gaussian, 2 Lorentzian")
        hdu.header["FPIWARN"] = any(
            m.diagnostics.get("joint_fpi", {}).get("quality", "OK") != "OK"
            for m in (self.model(f) for f in selected)
        )
        hdu.header["JNTFPI"] = any(
            bool(self.model(f).diagnostics.get("joint_fpi")) for f in selected
        )
        hdu.header["SIGREFIN"] = any(self.model(f).diagnostics.get("sigma_data_constrained",False) for f in selected)
        hdu.header["LSFFILL"] = any(
            self.model(f).diagnostics.get("filled", False) for f in selected
        )
        hdu.header["BASIS"] = "CHEBYSHEV"
        hdu.header["COORDSYS"] = "NATIVE_PIXEL" if pixel else "LOG_WAVELENGTH"
        hdu.header["LSFFRAME"] = "DETECTOR" if pixel else "OBSERVED"
        if not pixel:
            hdu.header["LOGW0"] = LOGW0
            hdu.header["DLOGW"] = DLOGW
        return hdu

    @classmethod
    def from_hdul(cls, hdul):
        """Read the calibration from the GLOBAL_LSF extension of open FITS HDUs.

        Parameters
        ----------
        hdul : astropy.io.fits.HDUList
            An apLSF, combined LSF or apVisit file.

        Returns
        -------
        calibration : NativeLSFCalibration
        """
        h = hdul["GLOBAL_LSF"]
        pixel = (
            h.header.get("LSFVER") == 2
            and h.header.get("COORDSYS") == "NATIVE_PIXEL"
            and h.header.get("LSFFRAME") == "DETECTOR"
        )
        wavelength = (
            h.header.get("LSFVER") == 1
            and h.header.get("LOGW0") == LOGW0
            and h.header.get("DLOGW") == DLOGW
            and h.header.get("LSFFRAME") == "OBSERVED"
        )
        if h.header.get("BASIS") != "CHEBYSHEV" or not (pixel or wavelength):
            raise ValueError("Unknown global native LSF coordinate convention")
        models = {}
        for r in h.data:
            flat = np.array(r["COEFFICIENTS"], float)
            count = int(r["NFIELD"]) * int(r["NCOEF"])
            if count > flat.size or np.any(flat[count:] != 0):
                raise ValueError("Invalid global LSF coefficient count or padding")
            co = flat[:count].reshape(int(r["NFIELD"]), int(r["NCOEF"]))
            if not np.isfinite(co).all() or float(r["SCALE"]) <= 0:
                raise ValueError("Invalid global native LSF coefficients or scale")
            fiber = int(r["FIBER"])
            if fiber in models or not 1 <= fiber <= 300:
                raise ValueError("Invalid or duplicate global LSF fiber")
            args = (
                co,
                float(r["ORIGIN"]),
                float(r["SCALE"]),
                int(r["HORDER"]),
                json.loads(r["DIAGNOSTICS"]),
            )
            if pixel:
                offsets = np.array(r["CHIP_OFFSETS"], float)
                if (
                    offsets.shape != (3,)
                    or not np.isfinite(offsets).all()
                    or int(r["NPIX"]) < 2
                ):
                    raise ValueError("Invalid native pixel coordinate mapping")
                models[fiber] = NativePixelLSF(
                    *args, chip_offsets=offsets, npix=int(r["NPIX"]),
                    centred=h.header.get("LSFCENT", "H1ZERO") == "GAUSSIAN",
                    fixed_wing=np.array(r["FIXED_WING"], float).reshape(3, 2)
                    if "FIXED_WING" in h.columns.names else None,
                    wing_type=check_wing_type(h.header.get("WINGTYPE", 1)),
                )
                if h.header.get("LSFUPD", "NONE") == "CHIP_ADDITIVE":
                    from .joint_lsf import ChipAdjustedLSF
                    base = models[fiber]
                    diagnostics = base.diagnostics
                    base.diagnostics = {}
                    models[fiber] = ChipAdjustedLSF(
                        base,
                        np.array(r["CHIP_SIGMA_OFFSETS"], float).reshape(3, 2),
                        bool(h.header.get("WINGFOLW", True)),
                    )
                    models[fiber].diagnostics = diagnostics
            else:
                models[fiber] = NativePolynomialLSF(*args)
        status = {
            f: (
                "FILLED_" + m.diagnostics.get("fill_method", "UNKNOWN").upper()
                if m.diagnostics.get("filled", False)
                else "OK"
            )
            for f, m in models.items()
        }
        if "FIBER_STATUS" in hdul:
            status.update(
                {int(r["FIBER"]): str(r["STATUS"]) for r in hdul["FIBER_STATUS"].data}
            )
        provenance = (
            json.loads(hdul["PROVENANCE"].data["JSON"][0])
            if "PROVENANCE" in hdul
            else {}
        )
        return cls(models, status, provenance)

    @classmethod
    def read(cls, filename):
        """Read a calibration from a FITS file with a GLOBAL_LSF extension.

        Parameters
        ----------
        filename : str or Path
            An apLSF file written by :meth:`write` (any chip), the combined
            ``global_output`` file, or an apVisit file.  Checksums are
            verified.

        Returns
        -------
        calibration : NativeLSFCalibration
        """
        with fits.open(filename, checksum=True) as hdul:
            return cls.from_hdul(hdul)

    def write(
        self,
        files,
        outputs,
        *,
        global_output=None,
        overwrite=False,
        halfwidth=16,
        projection_degree=3,
        max_projection_error=0.01,
        extra_hdus=None,
        header_cards=None,
    ):
        """Write the apLSF-a/b/c files (and optionally one combined file).

        Each chip file has, as classic apLSF files: the primary image
        LSFPARS, (nparam, 300), the parameter vector of each fiber row in
        the per-chip layout (binsize 1, native pixels; the visit
        combination converts it to half pixels); extension 1, the profiles
        evaluated at every pixel, (2*halfwidth+1, 300, npix); and the
        GLOBAL_LSF table with the exact model of every fiber.  Headers have
        LSFMETHD = 3.  For pixel models the per-chip vectors are exact; for
        log-wavelength models they are projections
        (:func:`project_native_parameters`) and fail if worse than
        ``max_projection_error``.  Files are written to temporary names
        and moved into place at the end.

        Parameters
        ----------
        files : sequence of str
            The three ap1D files the calibration was fit to (wavelengths
            from HDU 4), or three apWave files (WAVELENGTH extension).
        outputs : sequence of str
            The three apLSF files to write.
        global_output : str, optional, keyword-only
            Also write a file with just the GLOBAL_LSF table.
        overwrite : bool, optional, keyword-only
            Replace existing files.  Default False (raise if any exists).
        halfwidth : int, optional, keyword-only
            Half width of the evaluated profiles.  Default 16.
        projection_degree : int, optional, keyword-only
            Degree of the projected vectors (log-wavelength models).
            Default 3.
        max_projection_error : float, optional, keyword-only
            Largest allowed relative projection error.  Default 0.01.
        extra_hdus : sequence of HDU, optional, keyword-only
            Appended to every chip file (e.g. the DAILY_LSF table).
        header_cards : dict, optional, keyword-only
            Extra primary-header keywords for every chip file.

        Notes
        -----
        The headers do not set LSFMETH, so
        :func:`apogee_drp.apred.cal.telluric.build_telluric` currently
        treats these files as non-Gauss-Hermite.
        """
        if len(files) != 3 or len(outputs) != 3 or halfwidth < 8:
            raise ValueError("Supply three input/output paths and halfwidth>=8")
        allpaths = list(outputs) + ([] if global_output is None else [global_output])
        if len(set(map(str, allpaths))) != len(allpaths):
            raise ValueError("Output paths must differ")
        for path in allpaths:
            if Path(path).exists() and not overwrite:
                raise FileExistsError(path)
        status_rows = []
        for f in range(1, 301):
            diagnostics = self.models[f].diagnostics if f in self.models else {}
            current = self.status.get(f, "not fitted")
            status_rows.append(
                (
                    f,
                    current,
                    bool(diagnostics.get("filled", False)),
                    str(diagnostics.get("original_failure", current)),
                    ",".join(map(str, diagnostics.get("source_fibers", []))),
                    float(
                        diagnostics.get("joint_fpi", {}).get(
                            "fwhm_kms_at_reference", np.nan
                        )
                    ),
                    float(
                        diagnostics.get("joint_fpi", {}).get("fwhm_error_kms") or np.nan
                    ),
                    diagnostics.get("joint_fpi", {}).get(
                        "quality",
                        "AIRGLOW_FALLBACK"
                        if diagnostics.get("joint_fpi_fallback")
                        else "NOT_USED",
                    ),
                    bool(diagnostics.get("joint_fpi", {}).get("fitted", False)),
                    bool(diagnostics.get("sigma_data_constrained",False)),
                    diagnostics.get("sigma_refinement",{}).get("status",
                        "NOT_CHECKED" if diagnostics.get("filled",False) else "DIRECT_FIT"),
                    # The fit fell back from the clean to the full line list.
                    bool(diagnostics.get("line_catalog_fallback", False)),
                )
            )
        status = Table(
            rows=status_rows,
            names=["FIBER", "STATUS", "FILLED", "ORIGINAL_STATUS", "SOURCES",
                   "FPI_FWHM", "FPI_ERR", "FPIQUAL", "FPI_FIT",
                   "SIGMA_REFINED", "PEAK_CHECK", "FULLCAT"],
        )
        status["FPI_FWHM"].unit = "km/s"
        status["FPI_ERR"].unit = "km/s"
        status_hdu = fits.BinTableHDU(status, name="FIBER_STATUS")
        offsets = np.arange(-halfwidth, halfwidth + 1)
        prepared = []
        try:
            for chip, (source, target) in enumerate(zip(files, outputs)):
                with fits.open(source, memmap=True) as hdul:
                    header = hdul[0].header.copy()
                    hdu = hdul["WAVELENGTH"] if "WAVELENGTH" in hdul else hdul[4]
                    wavelengths = np.array(hdu.data, float)
                if wavelengths.shape[0] != 300:
                    raise ValueError("Expected 300 native fiber rows")
                npix = wavelengths.shape[1]
                projections = {}
                errors = {}
                cube = np.full((len(offsets), 300, npix), np.nan, dtype=np.float32)
                for fiber, m in self.models.items():
                    row = 300 - fiber
                    wave = wavelengths[row]
                    if isinstance(m, NativePixelLSF):
                        if m.npix != npix:
                            raise ValueError(
                                "Native pixel model and detector size differ"
                            )
                        packed, error = m.parameters(chip), 0.0
                    else:
                        packed, error = project_native_parameters(
                            m, wave, projection_degree, halfwidth
                        )
                    # Doppler evaluates these polynomials past the chip ends.
                    packed, error = _doppler_safe(packed, error, npix, offsets)
                    if error > max_projection_error:
                        raise ValueError(
                            f"Native compatibility projection chip {chip}, fiber {fiber}: {error:.3%} exceeds {max_projection_error:.3%}"
                        )
                    projections[fiber] = packed
                    errors[fiber] = error
                    if isinstance(m, NativePixelLSF):
                        cube[:, row] = m.native_profiles(
                            np.arange(npix), offsets, chip
                        ).T
                    else:
                        cube[:, row] = _native_profiles(
                            m, wave, np.arange(npix), offsets
                        ).T
                npar = max(map(len, projections.values()))
                pars = np.full((npar, 300), np.nan)
                for f, v in projections.items():
                    pars[:, 300 - f] = 0
                    pars[: len(v), 300 - f] = v
                header["LSFMETHD"] = (3, "Global fit to all three chips per fiber")
                header["JNTFPI"] = any(
                    bool(m.diagnostics.get("joint_fpi")) for m in self.models.values()
                )
                header["FPIWARN"] = any(
                    m.diagnostics.get("joint_fpi", {}).get("quality", "OK") != "OK"
                    for m in self.models.values()
                )
                header["LSFVER"] = 1
                header["LSFCOORD"] = "PIXEL"
                header["LSFGLOB"] = True
                header["EXTNAME"] = "LSFPARS"
                header["BINSIZE"] = 1.0
                pixel_model = all(
                    isinstance(m, NativePixelLSF) for m in self.models.values()
                )
                header["PIXEXACT"] = pixel_model
                for key, value in (header_cards or {}).items():
                    header[key] = value
                header.add_history(
                    "GLOBAL_LSF contains the shared per-fiber native model."
                )
                header.add_history(
                    "Primary parameters are exact algebraic pixel exports."
                    if pixel_model
                    else "Primary parameters are compatibility projections of the wavelength model."
                )
                primary = fits.PrimaryHDU(pars, header=header)
                image = fits.ImageHDU(cube, name="LSF ARRAY")
                image.header["CRVAL3"] = -halfwidth
                image.header["CRPIX3"] = 1
                image.header["CDELT3"] = 1
                image.header["BINSIZE"] = 1.0
                quality = fits.BinTableHDU(
                    Table(
                        rows=sorted(errors.items()), names=["FIBER", "MAX_PEAK_ERROR"]
                    ),
                    name="PROJECTION_QA",
                )
                product = fits.HDUList(
                    [primary, image, self.global_hdu(), status_hdu.copy(), quality]
                    + [h.copy() for h in (extra_hdus or [])]
                )
                # Stage all three products before replacing any existing product.
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                fd, temp = tempfile.mkstemp(
                    prefix=Path(target).name + ".stage.", dir=Path(target).parent
                )
                os.close(fd)
                prepared.append((temp, target))
                from .. import datamodel as dm
                dm.write_files(
                    dm.from_hdus("LSF", product, {"lsfcoef": pars, "lsfarray": cube}),
                    "LSF", temp, overwrite=True, checksum=True)
                _publish_mode(temp)
                del cube, product
            if global_output is not None:
                head = fits.Header()
                head["JNTFPI"] = any(
                    bool(m.diagnostics.get("joint_fpi")) for m in self.models.values()
                )
                head["LSFMETHD"] = 3
                head["LSFVER"] = 1
                primary = fits.PrimaryHDU(header=head)
                prov = fits.BinTableHDU(
                    Table(rows=[(json.dumps(self.provenance),)], names=["JSON"]),
                    name="PROVENANCE",
                )
                _atomic_fits(
                    fits.HDUList([primary, self.global_hdu(), status_hdu.copy(), prov]),
                    global_output,
                    overwrite,
                )
            for temp, target in prepared:
                if overwrite:
                    os.replace(temp, target)
                else:
                    os.link(temp, target)
                    os.unlink(temp)
        finally:
            for temp, _ in prepared:
                if os.path.exists(temp):
                    os.unlink(temp)
        return [str(p) for p in allpaths]


def visit_global_lsf_hdu(chip_files, fiber):
    """Make the GLOBAL_LSF HDU of one fiber for its apVisit file.

    Parameters
    ----------
    chip_files : sequence of str
        The visit's apLSF files, chips a, b, c.
    fiber : int
        Fiber ID.

    Returns
    -------
    hdu : astropy.io.fits.BinTableHDU or None
        One-row GLOBAL_LSF table of the fiber; an empty table with
        LSFSTAT = "NO_LSF" if the calibration has no model for it; None
        for classic apLSF files without GLOBAL_LSF.

    Raises
    ------
    ValueError
        If not all three files are given, classic and global files are
        mixed, or the chips disagree on the fiber's model.
    """
    return _visit_global_lsf_hdu(chip_files, fiber)


from functools import lru_cache


@lru_cache(maxsize=12)
def _cached_calibration(path, modified_ns, size):
    """Read the global LSF calibration of a file (None if it has none); the
    arguments let the cache notice a changed file.
    """
    with fits.open(path, memmap=True) as h:
        return NativeLSFCalibration.from_hdul(h) if "GLOBAL_LSF" in h else None


def _visit_global_lsf_hdu(chip_files, fiber):
    """HDU with the global LSF of one fiber from the three chip calibration
    files, for an apVisit file (None if there are none).
    """
    if not any(chip_files):
        return None
    if len(chip_files) != 3 or not all(chip_files):
        raise ValueError("All three chip calibration paths are required")
    calibrations = []
    for path in chip_files:
        stat = Path(path).stat()
        calibrations.append(
            _cached_calibration(
                str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size
            )
        )
    if all(c is None for c in calibrations):
        return None
    if any(c is None for c in calibrations):
        raise ValueError("Cannot mix global and classic chip LSF calibrations")
    available = [int(fiber) in c.models for c in calibrations]
    if not any(available):
        hdu = calibrations[0].global_hdu()
        hdu.data = hdu.data[:0].copy()
        hdu.header["LSFFILL"] = False
        hdu.header["SIGREFIN"] = False
        hdu.header["JNTFPI"] = False
        hdu.header["FPIWARN"] = False
        hdu.header["LSFSTAT"] = "NO_LSF"
        hdu.header["FIBERID"] = int(fiber)
        return hdu
    if not all(available):
        raise ValueError("Chip calibrations disagree on fiber LSF availability")
    models = [c.model(fiber) for c in calibrations]
    first = models[0]
    for other in models[1:]:
        if (
            type(first) is not type(other)
            or first.horder != other.horder
            or (
                isinstance(first, NativePixelLSF)
                and (
                    first.npix != other.npix
                    or not np.array_equal(first.chip_offsets, other.chip_offsets)
                )
            )
            or first.origin != other.origin
            or first.scale != other.scale
            or not np.array_equal(first.coefficients, other.coefficients)
            or not np.array_equal(
                getattr(first, "chip_coefficients", None),
                getattr(other, "chip_coefficients", None),
            )
        ):
            raise ValueError(
                "Chip calibrations do not share the same global native LSF"
            )
    return calibrations[0].global_hdu([int(fiber)])
