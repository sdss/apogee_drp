"""Native numerical backend methods for :func:`ap1dvisit`.

``NativeVisitBackendMixin`` deliberately implements the portable reduction
stages only. A site backend subclasses it and supplies plan parsing, SDSS file
resolution, calibration discovery, plug-map loading, and summary/database I/O.
This keeps filesystem policy separate from the translated IDL numerics.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...utils import records

from .combine import dither_combine
from .flux import flux_calibrate as native_flux_calibrate
from .io import BADERR, read_cframes, write_cframes as native_write_cframes
from .products import write_visit_products as native_write_visit_products
from .shift import dither_shift as native_dither_shift




class NativeVisitBackendMixin:
    """The numerical steps of the visit reduction, for a backend to inherit.

    Implements the :class:`~.driver.VisitBackend` methods that do not
    depend on where files live, using the Python ports:

    ===========================  =========================================
    Method                       Uses
    ===========================  =========================================
    ``dither_shift``             :func:`~.shift.dither_shift` (xcorr)
    ``sky_subtract``             :mod:`apogee_drp.apred.sky`
    ``telluric_correct``         :mod:`apogee_drp.apred.sky.telluric`
    ``combine_dithers``          :func:`~.combine.dither_combine`
    ``flux_calibrate``           :func:`~.flux.flux_calibrate`
    ``write_cframes``            :func:`~.io.write_cframes`
    ``write_visit_products``     :func:`~.output.write_visit_products`
    ``load_frame``               :func:`~.io.read_cframes`
    ===========================  =========================================

    plus header and array helpers.  A subclass supplies the file-system
    part (plans, file names, calibrations, plugmaps, summaries); see
    :class:`~.apload_backend.ApLoadVisitBackend`.

    Without overriding, these plan keys are needed: ``telluric_files``
    (three preconvolved apTelluric files, unless ``telluric_models``
    holds the models), and ``plate_files`` and ``visit_directory`` for
    the products.  A subclass may override :meth:`resolve_telluric_files`
    and :meth:`visit_product_options` to find them in the SDSS tree, as
    ApLoadVisitBackend does.
    """

    def load_frame(self, files: Sequence[str], *, kind: str) -> Any:
        """Load apCframe files natively; ap1D loading is site specific."""
        if kind.lower() == "cframe":
            return read_cframes(files)
        raise NotImplementedError(
            "site backend must implement native ap1D loading"
        )

    def header_value(
        self, frame: Any, keyword: str, default: Any = None, chip: int = 0
    ) -> Any:
        """Return a header keyword of chip ``chip`` (FITS header or dict), or
        ``default``.
        """
        header = records.get_field(records.chip(frame, chip), "header")
        try:
            return header.get(keyword, default)
        except AttributeError:
            return records.get_field(header, keyword, default)

    def add_header(
        self,
        frame: Any,
        keyword: str,
        value: Any,
        comment: str | None = None,
    ) -> None:
        """Set a header keyword on all three chips."""
        for index in range(3):
            header = records.get_field(records.chip(frame, index), "header")
            header[keyword] = (value, comment) if comment else value

    def add_history(self, frame: Any, text: str) -> None:
        """Append a HISTORY line to all three chips (FITS headers or dicts)."""
        for index in range(3):
            header = records.get_field(records.chip(frame, index), "header")
            try:
                header.add_history(text)
            except AttributeError:
                history = header.setdefault("HISTORY", [])
                if isinstance(history, str):
                    history = [history]
                    header["HISTORY"] = history
                history.append(text)

    def chip_pixel_arrays(
        self, frame: Any, chip: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (flux, error, mask) of one chip; the error may be stored as
        ``err`` or ``error``.
        """
        data = records.chip(frame, chip)
        error = records.get_field(data, "err", records.MISSING)
        if error is records.MISSING:
            error = records.get_field(data, "error")
        return (
            np.asarray(records.get_field(data, "flux")),
            np.asarray(error),
            np.asarray(records.get_field(data, "mask")),
        )

    def chip_arrays(
        self, frame: Any, chip: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (flux, error) of one chip."""
        data = records.chip(frame, chip)
        return np.asarray(records.get_field(data, "flux")), np.asarray(records.get_field(data, "err"))

    def dither_shift(
        self,
        reference: Any,
        frame: Any,
        *,
        plugmap: Any,
        plan: Mapping[str, Any],
        plotfile: str,
        nofit: bool,
    ) -> dict[str, Any]:
        # ap1dvisit.pro always calls APDITHERSHIFT with /xcorr.
        """Measure the dither shift with the native port of APDITHERSHIFT
        (cross-correlation by default, as ap1dvisit.pro).
        """
        mode = str(plan.get("dither_shift_mode", "xcorr")).lower()
        result = native_dither_shift(reference, frame,
                                     xcorr=mode in {"xcorr", "correlation"},
                                     object_spectra=bool(plan.get("dither_object_spectra",
                                                                  False)), plugmap=plugmap, nofit=nofit,
                                     mjd=int(plan.get("mjd", 999999)))
        return asdict(result)

    def wavelength_calibrate(self, frame: Any, **kwargs: Any) -> Any:
        """Use wavelength calibration already written into the ap1D files.

        Current production reductions run the Python ``bin/ap1dwavecal``
        command before ``ap1dvisit``.  This compatibility hook therefore
        validates the wavelength products instead of rerunning the retired
        IDL visit-stage routine.
        """

        for index in range(3):
            chip = records.chip(frame, index)
            flux = np.asarray(records.get_field(chip, "flux"))
            wavelength = np.asarray(records.get_field(chip, "wavelength"))
            wcoef = np.asarray(records.get_field(chip, "wcoef"))
            if wavelength.shape != flux.shape:
                raise ValueError(
                    "ap1D wavelength array must match [fiber,pixel] flux shape"
                )
            if wcoef.ndim != 2 or wcoef.shape[0] != flux.shape[0]:
                raise ValueError(
                    "ap1D wavelength coefficients must have one row per fiber"
                )
        return frame

    def sky_subtract(
            self, frame: Any, *, plugmap: Any, force: bool
    ) -> tuple[Any, Any]:
        """Subtract the sky with the native APSKYSUB port; returns (frame,
        metrics).
        """
        from ..sky.subtract import sky_subtract as native_sky_subtract
        return native_sky_subtract(frame, plugmap, force=force, return_metrics=True)

    
    def resolve_telluric_files(
        self, frame: Any, plan: Mapping[str, Any]
    ) -> Sequence[str]:
        """Return the three apTelluric model files listed in the plan."""
        files = plan.get("telluric_files")
        if files is None:
            raise ValueError(
                "plan requires telluric_files or pre-sampled telluric_models"
            )
        if len(files) != 3:
            raise ValueError("telluric_files must contain three chip files")
        return files

    def telluric_correct(
        self,
        frame: Any,
        *,
        plugmap: Any,
        plan: Mapping[str, Any],
        plots_dir: str,
        test: bool,
        force: bool,
    ) -> tuple[Any, Any]:
        """Telluric-correct the frame with the native APTELLURIC port.

        Uses pre-sampled models from the plan when present, otherwise loads
        and convolves the apTelluric files.
        """
        from ..sky.telluric import (
            load_preconvolved_telluric,
            telluric_correct_frame,
        )

        models = plan.get("telluric_models")
        if models is None:
            models = load_preconvolved_telluric(
                self.resolve_telluric_files(frame, plan), frame
            )
        result = telluric_correct_frame(
            frame,
            plugmap,
            models,
            starfitopt=int(plan.get("starfitopt", 1)),
            force=force,
            single=str(plan.get("platetype", "")).lower() == "single",
            telescope=str(plan.get("telescope", "apo25m")),
        )
        return result.frame, result.tellstar

    def write_cframes(
        self, frame: Any, plugmap: Any, files: Sequence[str]
    ) -> None:
        """Write the frame as apCframe files."""
        native_write_cframes(
            frame,
            plugmap,
            files,
            pipeline_version=getattr(self, "pipeline_version", None),
        )

    def shift_result(self, frame: Any) -> Mapping[str, Any]:
        """Return the frame's dither-shift result as a mapping (dict, dataclass
        or one-row SHIFT table).
        """
        shift = records.get_field(frame, "shift", {})
        if isinstance(shift, Mapping):
            return shift
        if hasattr(shift, "__dataclass_fields__"):
            return asdict(shift)
        # One-row SHIFT table read back from an apCframe file
        names = getattr(shift, "colnames", None) or \
            getattr(getattr(shift, "dtype", None), "names", None)
        if names:
            if len(shift) == 0:
                return {}
            out = {str(n).lower(): np.asarray(shift[n][0]) for n in names}
            if "chipshift" in out and out["chipshift"].shape == (2, 3):
                out["chipshift"] = out["chipshift"].T   # IDL fltarr(3,2)
            return out
        return {
            name: getattr(shift, name)
            for name in ("shiftfit", "shifterr", "chipshift", "chipfit")
            if hasattr(shift, name)
        }

    def combine_dithers(
        self,
        frames: Sequence[Any],
        shifts: Sequence[Any],
        *,
        plugmap: Any,
        nodither: bool,
    ) -> tuple[Any, Any]:
        """Combine dithered frames with the native APDITHERCOMB port, passing
        each fiber's object type (sky fibers are not normalized).
        """
        fiberdata = records.get_field(plugmap, "fiberdata")
        fiberids = np.asarray(records.get_field(fiberdata, "fiberid"), dtype=int)
        objtypes = np.asarray(records.get_field(fiberdata, "objtype")).astype(str)
        nfibers = np.asarray(records.get_field(records.chip(frames[0], 0), "flux")).shape[0]
        fiber_types = np.full(nfibers, "", dtype=object)
        rows = 300 - fiberids
        valid = (rows >= 0) & (rows < nfibers)
        fiber_types[rows[valid]] = objtypes[valid]
        return dither_combine(list(frames),shifts,fiber_types=fiber_types,no_dither=nodither)

    def flux_calibrate(self, frame: Any, *, plugmap: Any) -> Any:
        """Apply the native AP1DFLUXING relative flux calibration."""
        return native_flux_calibrate(frame, plugmap)

    def visit_product_options(
        self, plan: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Options for writing the visit products, taken from the plan."""
        return {
            "plate_files": plan.get("plate_files"),
            "visit_directory": plan["visit_directory"],
            "single": str(plan.get("platetype", "")).lower() == "single",
            "mjdfrac": plan.get("mjdfrac"),
            "telescope": plan.get("telescope", "apo25m"),
            "reduction_version": plan.get("reduction_version", ""),
            "software_version": plan.get("software_version", ""),
        }

    def write_visit_products(
        self,
        frame: Any,
        *,
        plan: Mapping[str, Any],
        plugmap: Any,
        shifts: Sequence[Any],
        pairs: Any,
        survey: str,
        relflux: np.ndarray,
    ) -> Any:
        """Write the apPlate and apVisit products natively."""
        options = self.visit_product_options(plan)
        return native_write_visit_products(
            frame,
            plugmap,
            shifts,
            pairs,
            survey=survey,
            relflux=relflux,
            **options,
        )

    def fiber_data(self, plugmap: Any) -> Any:
        """Return the plugmap fiber table."""
        return records.get_field(plugmap, "fiberdata")

    def set_plugmap_mjd(self, plugmap: Any, mjd: int) -> None:
        """Set the plugmap MJD."""
        records.set_field(plugmap, "mjd", int(mjd))

    @property
    def bad_error(self) -> float:
        """The error value that marks a bad pixel in the products (BADERR)."""
        return float(BADERR)
