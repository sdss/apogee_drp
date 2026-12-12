"""Production filesystem adapter for the Python :mod:`ap1dvisit` port.

The spectroscopy lives in :class:`~.backend.NativeVisitBackendMixin`.  This
module only connects that implementation to the existing APOGEE ``ApLoad``,
plan, and platedata APIs.  Imports of the full DRP are intentionally lazy so
the numerical translation remains usable as a standalone package.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from ...utils import records

from .backend import NativeVisitBackendMixin
from .models import ChipFrame, VisitFrame

_CHIPS = ("a", "b", "c")


# ap1dvisit.pro visitstr (column order and IDL types)
VISITSTR_FIELDS = [
    ("apogee_id", ""), ("target_id", ""), ("file", ""), ("uri", ""),
    ("apred_vers", ""), ("fiberid", np.int16(0)), ("plate", "0"),
    ("exptime", np.float32(0)), ("nframes", np.int32(0)), ("mjd", np.int32(0)),
    ("telescope", ""), ("survey", ""), ("field", ""), ("design", ""),
    ("programname", ""), ("objtype", ""), ("assigned", np.int16(0)),
    ("on_target", np.int16(0)), ("valid", np.int16(0)), ("too", "F"),
    ("delta_ra", np.float64(0)), ("delta_dec", np.float64(0)),
    ("ra", np.float64(0)), ("dec", np.float64(0)), ("glon", np.float64(0)),
    ("glat", np.float64(0)), ("healpix", np.int32(0)),
    ("relflux", np.float32(0)), ("mtpflux", np.float32(0)),
    ("jmag", np.float32(0)), ("jerr", np.float32(0)), ("hmag", np.float32(0)),
    ("herr", np.float32(0)), ("kmag", np.float32(0)), ("kerr", np.float32(0)),
    ("src_h", ""), ("pmra", np.float32(0)), ("pmdec", np.float32(0)), ("pm_src", ""),
    ("apogee_target1", np.int32(0)), ("apogee_target2", np.int32(0)),
    ("apogee_target3", np.int32(0)), ("apogee_target4", np.int32(0)),
    ("sdss5_target_pks", ""), ("sdss5_target_catalogids", ""),
    ("sdss5_target_carton_pks", ""), ("sdss5_target_cartons", ""),
    ("sdss5_target_flagshex", ""), ("brightneicount", np.int16(0)),
    ("brightneiflag", np.int16(0)), ("brightneifluxfrac", np.float32(0)),
    ("catalogid", np.int64(0)), ("sdss_id", np.int64(0)),
    ("ra_sdss_id", np.float64(0)), ("dec_sdss_id", np.float64(0)),
    ("gaia_release", ""), ("gaia_sourceid", np.int64(0)),
    ("gaia_plx", np.float32(0)), ("gaia_plx_error", np.float32(0)),
    ("gaia_pmra", np.float32(0)), ("gaia_pmra_error", np.float32(0)),
    ("gaia_pmdec", np.float32(0)), ("gaia_pmdec_error", np.float32(0)),
    ("gaia_gmag", np.float32(0)), ("gaia_gerr", np.float32(0)),
    ("gaia_bpmag", np.float32(0)), ("gaia_bperr", np.float32(0)),
    ("gaia_rpmag", np.float32(0)), ("gaia_rperr", np.float32(0)),
    ("sdssv_apogee_target0", np.int64(0)), ("firstcarton", ""), ("cadence", ""),
    ("program", ""), ("category", ""), ("targflags", ""), ("snr", np.float32(0)),
    ("visitflag", np.int32(0)), ("visitflags", ""), ("dateobs", ""),
    ("jd", np.float64(0)),
]



def _gitvers() -> str:
    """apogee_drp git hash, as IDL getgitvers()."""
    try:
        from ...utils.plan import getgitvers
        return getgitvers()
    except Exception:
        return ""


def _hdu_by_name(hdul: fits.HDUList, name: str, fallback: int | None = None) -> Any:
    """Return the data of the HDU whose EXTNAME matches ``name`` (spaces and
    case ignored), else of HDU ``fallback``, else None.
    """
    wanted = name.replace(" ", "").upper()
    for hdu in hdul[1:]:
        extname = str(hdu.header.get("EXTNAME", "")).replace(" ", "").upper()
        if extname == wanted:
            return hdu.data
    if fallback is not None and fallback < len(hdul):
        return hdul[fallback].data
    return None


def _fiber_major(data, nfiber, name):
    """Return a two-dimensional calibration array with fibers in rows."""
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got {array.shape}")
    if array.shape[0] == nfiber:
        return array.copy()
    if array.shape[1] == nfiber:
        return array.T.copy()
    raise ValueError(f"{name} has no {nfiber}-fiber axis: {array.shape}")


def _coefficients_by_fiber(frame, nfiber=300):
    """Files store wavelength/LSF coefficients [coef, fiber]; use [fiber, coef]."""
    for chip in frame:
        for name in ("wcoef", "lsfcoef"):
            value = getattr(chip, name, None)
            if value is None:
                continue
            value = np.asarray(value)
            if value.ndim == 2 and value.shape[1] == nfiber and value.shape[0] != nfiber:
                setattr(chip, name, value.T.copy())


def _pixel_image(data, shape, name):
    """Return a calibration image in (fiber, pixel) orientation."""
    array = np.asarray(data, dtype=np.float64)
    if array.shape == shape:
        return array.copy()
    if array.T.shape == shape:
        return array.T.copy()
    raise ValueError(f"{name} shape {array.shape} does not match frame {shape}")


class ApLoadVisitBackend(NativeVisitBackendMixin):
    """The production backend of :func:`~apogee_drp.apred.visit.driver.ap1dvisit`.

    It reads and writes files in the normal APOGEE reduction tree through
    :class:`~apogee_drp.utils.apload.ApLoad` (apPlan, plugmap/platedata,
    ap1D, apWave, apLSF, apFlux, apTelluric, apCframe, apPlate, apVisit,
    apVisitSum), and does the numerical steps (dither shift, sky,
    telluric, combination, flux calibration) with the methods inherited
    from :class:`~apogee_drp.apred.visit.backend.NativeVisitBackendMixin`.
    It is what ``apred`` uses.

    Parameters
    ----------
    apred : str
        Reduction version, e.g. ``"daily"``.
    telescope : str
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.
    verbose : bool, optional, keyword-only
        Print more detail.  Default False.
    ingest : bool, optional, keyword-only
        Load the apVisitSum rows into the ``apogee_drp.visit`` database
        table (as IDL ``dbingest_visit``).  Default False, so test runs
        do not touch the database.
    load : ApLoad, optional, keyword-only
        Loader to use.  Default: ``ApLoad(apred, telescope)``.
    plan_loader : callable, optional, keyword-only
        Replacement for :func:`apogee_drp.utils.plan.load` (tests).
    platedata_loader : callable, optional, keyword-only
        Replacement for the plugmap/platedata reader (tests).
    lsf_builder : callable, optional, keyword-only
        Called by ``make_lsf`` to build a missing LSF.
    visit_ingester : callable, optional, keyword-only
        Function given the visit rows to load them into the database;
        setting it enables ingestion even without ``ingest``.

    Attributes
    ----------
    load : ApLoad
        The loader used for every file name.
    apred, telescope : str
        As given.
    ingest : bool
        Whether visit rows are loaded into the database.

    Examples
    --------
    >>> from apogee_drp.apred.visit import ap1dvisit, ApLoadVisitBackend
    >>> backend = ApLoadVisitBackend("daily", "apo25m", ingest=False)   # doctest: +SKIP
    >>> backend.filename("Plate", mjd=61377, plate=12345, chip="a",
    ...                  field="mwm_galactic", directory=True)   # doctest: +SKIP
    >>> ap1dvisit(planfile, backend)                            # doctest: +SKIP
    """

    def __init__(
        self,
        apred: str,
        telescope: str,
        *,
        verbose: bool = False,
        ingest: bool = False,
        load: Any | None = None,
        plan_loader: Callable[..., MutableMapping[str, Any]] | None = None,
        platedata_loader: Callable[..., Any] | None = None,
        lsf_builder: Callable[[Any], Any] | None = None,
        visit_ingester: Callable[[Any], Any] | None = None,
    ) -> None:
        """Set up the backend for one reduction version and telescope.

        The loaders and builders can be replaced (for tests or other sites);
        by default they come from :mod:`apogee_drp.utils.apload`, the plan
        and platedata utilities and the LSF builder. ``ingest`` enables
        loading the visit summary into the database.
        """
        if load is None:
            from ...utils import apload

            load = apload.ApLoad(
                apred=apred, telescope=telescope, verbose=verbose
            )
        self.load = load
        self.apred = apred
        self.telescope = telescope
        self.verbose = verbose
        self.ingest = bool(ingest)
        self._plan_loader = plan_loader
        self._platedata_loader = platedata_loader
        self._lsf_builder = lsf_builder
        self._visit_ingester = visit_ingester
        self._last_products = None
        self.pipeline_version = ""

    def load_plan(
        self, planfile: str, *, verbose: bool
    ) -> MutableMapping[str, Any]:
        """Read an apPlan file and fill in the defaults the visit reduction
        relies on (version, telescope, plate type, file lists).
        """
        loader = self._plan_loader
        if loader is None:
            from ...utils import plan as plan_utils

            loader = plan_utils.load
        plan = dict(loader(planfile, verbose=verbose))
        plan.setdefault("apred_vers", self.apred)
        plan.setdefault("telescope", self.telescope)
        plan.setdefault("platetype", "normal")
        plan["mjd"] = int(plan["mjd"])
        plan["plateid"] = int(plan["plateid"])
        plan.setdefault("field", plan.get("fieldid", ""))
        plan["reduction_version"] = str(plan.get("apred_vers", self.apred))
        plan["software_version"] = str(plan.get("gitvers", "") or _gitvers())
        plan["visit_directory"] = str(
            Path(
                self.filename(
                    "Plate",
                    plate=plan["plateid"],
                    mjd=plan["mjd"],
                    field=plan["field"],
                    chip="a",
                    directory=True,
                )
            )
        )
        plan["plate_files"] = self._files(
            "Plate", plan=plan, chips=_CHIPS
        )
        self._current_plan = plan
        return plan

    def directories(self, plan: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the directory layout of this telescope for a plan."""
        return {
            "telescope": self.telescope,
            "instrument": getattr(self.load, "instrument", ""),
            "observatory": getattr(self.load, "observatory", ""),
            "prefix": getattr(self.load, "prefix", "ap"),
            "visit": plan.get("visit_directory", ""),
        }

    def filename(self, kind: str, **kwargs: Any) -> str:
        """Return an apload file name; ``chip`` and ``directory`` are passed
        through.
        """
        chip = kwargs.pop("chip", None)
        directory = bool(kwargs.pop("directory", False))
        return self.load.filename(kind, chip=chip, directory=directory, **kwargs)

    def _product_filename(self, kind: str, **kwargs: Any) -> str:
        """Resolve products whose sdss_access template uses ``reduction``."""

        if "reduction" in kwargs and hasattr(self.load, "allfile"):
            return str(self.load.allfile(kind, download=False, **kwargs))
        return str(self.load.filename(kind, **kwargs))

    def _files(
        self,
        kind: str,
        *,
        plan: Mapping[str, Any] | None = None,
        chips: Sequence[str] = _CHIPS,
        **kwargs: Any,
    ) -> list[str]:
        """Return the three per-chip paths of a product type, filling
        field/plate/MJD from the plan.
        """
        if plan is not None:
            for key in ("field", "plateid", "mjd"):
                target = "plate" if key == "plateid" else key
                if key in plan and target not in kwargs and kind in {
                    "Plate", "Cframe", "Visit", "VisitSum", "Tellstar"
                }:
                    kwargs[target] = plan[key]
        filenames = self.load.filename(kind, chip=list(chips), **kwargs)
        return [str(filenames[chip]) for chip in chips]

    def load_plugmap(
        self, plan: Mapping[str, Any], *, mapper_data: Any = None
    ) -> Any:
        """Load the plate data (plugmap) of the plan's first exposure via
        ``platedata.getdata``.
        """
        loader = self._platedata_loader
        if loader is None:
            from ...utils import platedata

            loader = platedata.getdata
        exposure0 = list(plan["APEXP"])[0]
        plate_type = str(plan.get("platetype", "normal")).lower()
        kwargs: dict[str, Any] = {
            "plugid": plan.get("plugmap"),
            "mapper_data": mapper_data,
            "fixfiberid": plan.get("fixfiberid", False),
            "badfiberid": plan.get("badfiberid"),
        }
        if plate_type == "single":
            kwargs.update(
                obj1m=records.optional_field(exposure0, "singlename"),
                starfiber=records.optional_field(exposure0, "single"),
            )
        elif plate_type == "twilight":
            kwargs["twilight"] = True
        return loader(
            int(plan["plateid"]),
            int(plan["mjd"]),
            str(plan.get("apred_vers", self.apred)),
            str(plan.get("telescope", self.telescope)),
            **kwargs,
        )

    def make_lsf(self, lsfid: Any) -> None:
        """Make the LSF calibration if needed, with the configured builder."""
        if self._lsf_builder is not None:
            self._lsf_builder(lsfid)
            return
        # LSF construction belongs to makecal.  Existing files are accepted;
        # a missing file is diagnosed by validate_files below.

    def calibration_files(
        self, plan: Mapping[str, Any], chips: Sequence[str]
    ) -> tuple[Sequence[str], Sequence[str]]:
        """Resolve the plan's wavelength (daily or multi-night) and LSF
        calibration files for the chips.
        """
        waveid = int(plan["waveid"])
        wave_product = "dailywave" if waveid < 10_000_000 else "wave"
        wave_files = self.load.product_files(wave_product, waveid)
        if len(wave_files) != 3:
            raise ValueError(
                f"{wave_product} {waveid} resolved to "
                f"{len(wave_files)} files"
            )
        wave_by_chip = dict(zip(_CHIPS, wave_files))
        wave = [wave_by_chip[chip] for chip in chips]
        lsf = self._files("LSF", num=plan["lsfid"], chips=chips)
        return wave, lsf
    
    def resolve_telluric_files(self, frame, plan):
        """Resolve the preconvolved Telluric calibration for this visit."""
        tellid = f"{plan['waveid']}-{plan['lsfid']}"
        files = self.load.product_files("telluric", tellid)
        if len(files) != 3:
            raise ValueError(
                f"Telluric product {tellid} resolved to {len(files)} files"
            )
        return files
    
    def read_relflux(self, filename: str) -> np.ndarray:
        """Read the relative-flux array of an apFlux file (HDU 2, or 1 for old
        files).
        """
        with fits.open(filename, memmap=False) as hdul:
            index = 2 if len(hdul) > 2 else 1
            return np.asarray(hdul[index].data, dtype=np.float32).squeeze()

    def frame_number(self, exposure: Any, plan: Mapping[str, Any]) -> str:
        """Return the 8-digit frame number of a plan exposure."""
        number = int(records.optional_field(exposure, "name", exposure))
        return f"{number:08d}"

    def one_d_files(
        self, plan: Mapping[str, Any], framenum: str, chips: Sequence[str]
    ) -> Sequence[str]:
        """Return the ap1D files of one exposure."""
        return self._files("1D", num=int(framenum), chips=chips)

    def cframe_files(
        self, plan: Mapping[str, Any], framenum: str, chips: Sequence[str]
    ) -> Sequence[str]:
        """Return the apCframe files of one exposure of the plan."""
        return self._files(
            "Cframe", plan=plan, num=int(framenum), chips=chips
        )

    def validate_files(
        self, files: Sequence[str], *, mjd: int, kind: str
    ) -> None:
        """Check that every file exists and that its header MJD matches the
        plan.
        """
        missing = [str(path) for path in files if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(
                f"missing {kind} file(s): " + ", ".join(missing)
            )
        for path in files:
            with fits.open(path, memmap=False) as hdul:
                header = hdul[0].header
                file_mjd = header.get("MJD5", header.get("MJD"))
                if file_mjd is not None and int(float(file_mjd)) != int(mjd):
                    raise ValueError(
                        f"{kind} file {path} has MJD {file_mjd}, expected {mjd}"
                    )

    def load_frame(self, files: Sequence[str], *, kind: str) -> Any:
        """Load a three-chip ap1D, apCframe or apPlate frame as a
        :class:`VisitFrame`.
        """
        lower = kind.lower()
        if lower == "cframe":
            plan = self._current_plan
            loaded = self.load.cframe(self._number_from_filename(files[0]),
                                      plan["plateid"], plan["mjd"], field=plan.get("field"))
            frame = VisitFrame.from_mapping(loaded)
            _coefficients_by_fiber(frame)
            return frame
        if lower == "plate":
            if len(files) == 1:
                first = str(files[0])
                files = [
                    first.replace("Plate-a-", f"Plate-{chip}-", 1)
                    for chip in _CHIPS
                ]
            return self._read_plate_files(files)
        if lower == "1d":
            number = self._number_from_filename(files[0])
            loaded = self.load.spectrum(number)
            frame = VisitFrame.from_mapping(loaded)
            for index, chip in enumerate(frame):
                chip.filename = str(files[index])
                # As IDL ap1dvisit ("using WCOEF from 1D..."): take the
                # wavelength coefficients from the ap1D WAVEPARS extension,
                # which ap1dwavecal has corrected for this exposure's
                # FPI/sky shift together with the WAVELENGTH image.  Without
                # them prepare_frame falls back to the reference apWave
                # coefficients, which disagree with the WAVELENGTH image and
                # offset the dither-combined wavelengths (and RVs).
                if chip.wcoef is None and Path(str(files[index])).exists():
                    with fits.open(files[index], memmap=False) as hdul:
                        wavepars = _hdu_by_name(hdul, "WAVEPARS")
                    if wavepars is not None:
                        chip.wcoef = _fiber_major(
                            wavepars, chip.flux.shape[0], "ap1D WAVEPARS")
            return frame
        raise ValueError(f"unsupported frame kind {kind!r}")

    @staticmethod
    def _number_from_filename(filename: str) -> int:
        """Exposure number from a file name such as
        ``apCframe-a-58190020.fits``.
        """
        stem = Path(filename).name.rsplit(".", 1)[0]
        return int(stem.rsplit("-", 1)[-1])

    def _read_plate_files(self, files: Sequence[str]) -> VisitFrame:
        # Plate loading is rarely reached (only when reusing an existing
        # product); reading the explicit files avoids reconstructing arguments.
        """Read three apPlate files into a :class:`VisitFrame`."""
        loaded = {
            chip: fits.open(path, memmap=False)
            for chip, path in zip(_CHIPS, files)
        }
        return self._convert_plate_hdus(loaded, files)

    def _convert_plate_hdus(
        self, loaded: Any, files: Sequence[str]
    ) -> VisitFrame:
        """Convert three open apPlate HDU lists (keyed by chip) into a
        :class:`VisitFrame`.
        """
        if not isinstance(loaded, Mapping) or not all(
            chip in loaded for chip in _CHIPS
        ):
            raise OSError("plate input does not contain three chip HDU lists")
        try:
            chips = []
            for index, chip_name in enumerate(_CHIPS):
                hdul = loaded[chip_name]
                flux = _hdu_by_name(hdul, "FLUX", 1)
                error = _hdu_by_name(hdul, "ERROR", 2)
                mask = _hdu_by_name(hdul, "MASK", 3)
                if flux is None or error is None or mask is None:
                    raise ValueError(f"plate chip {chip_name} lacks flux/error/mask")
                values: dict[str, Any] = {
                    "filename": str(files[index]), "header": hdul[0].header.copy(),
                    "flux": np.asarray(flux, dtype=np.float32).copy(),
                    "err": np.asarray(error, dtype=np.float32).copy(),
                    "mask": np.asarray(mask, dtype=np.int16).copy(),
                }
                optional = {
                    "wavelength": ("WAVELENGTH", 4, np.float64),
                    "sky": ("SKYFLUX", 5, np.float32),
                    "skyerr": ("SKYERROR", 6, np.float32),
                    "telluric": ("TELLURIC", 7, np.float32),
                    "telluricerr": ("TELLURICERROR", 8, np.float32),
                    "wcoef": ("WAVECOEFFICIENTS", 9, np.float64),
                    "lsfcoef": ("LSFCOEFFICIENTS", 10, np.float64),
                }
                for name, (extname, fallback, dtype) in optional.items():
                    value = _hdu_by_name(hdul, extname, fallback)
                    if value is not None:
                        values[name] = np.asarray(value, dtype=dtype).copy()
                chips.append(ChipFrame(**values))
            frame = VisitFrame(*chips)
            _coefficients_by_fiber(frame)
            frame.validate()
            return frame
        finally:
            for hdul in loaded.values():
                close = getattr(hdul, "close", None)
                if close is not None:
                    close()

    def prepare_frame(
        self,
        frame: Any,
        *,
        plan: Mapping[str, Any],
        wavefiles: Sequence[str],
        lsffiles: Sequence[str],
        plate_dir: str,
        newwave: bool,
    ) -> Any:
        """Attach wavelength and LSF calibrations to a loaded ap1D frame.

        The LSF coefficients come from the apLSF files; the wavelength
        coefficients from the apWave/apWaveFPI files, re-evaluated on the
        pixel grid.
        """
        if isinstance(frame, Mapping):
            frame = VisitFrame.from_mapping(frame)
        for index, chip_name in enumerate(_CHIPS):
            chip = frame.chip(chip_name)
            shape = chip.flux.shape
            nfiber = shape[0]
            with fits.open(lsffiles[index], memmap=False) as hdul:
                lsf_data = next((hdu.data for hdu in hdul if hdu.data
                                 is not None and np.asarray(hdu.data).ndim == 2 and
                                 nfiber in np.asarray(hdu.data).shape), None, )
                if lsf_data is None:
                    raise ValueError(
                        f"no two-dimensional LSF coefficient array with "
                        f"{nfiber} fibers in {lsffiles[index]}"
                    )
                chip.lsfcoef = _fiber_major(lsf_data, nfiber, "LSF coefficients")
            if newwave or chip.wcoef is None or chip.wavelength is None:
                with fits.open(wavefiles[index], memmap=False) as hdul:
                    if newwave or chip.wcoef is None:
                        chip.wcoef = _fiber_major(
                            hdul[1].data, nfiber, "wave coefficients")
                    if newwave or chip.wavelength is None:
                        chip.wavelength = _pixel_image(
                            hdul[2].data, shape, "wavelength image")
            chip.lsffile = str(lsffiles[index])
            chip.wavefile = str(wavefiles[index])
            chip.wave_dir = str(plate_dir)
            if chip.sky is None:
                chip.sky = np.zeros(shape, dtype=np.float32)
            if chip.skyerr is None:
                chip.skyerr = np.zeros(shape, dtype=np.float32)
            if chip.telluric is None:
                chip.telluric = np.ones(shape, dtype=np.float32)
            if chip.telluricerr is None:
             chip.telluricerr = np.zeros(shape, dtype=np.float32)
        return frame

    def plate_file(self, plan: Mapping[str, Any]) -> str:
        """Return the first apPlate file of the plan."""
        return str(plan["plate_files"][0])

    def visit_summary_file(self, plan: Mapping[str, Any], plugmap: Any) -> str:
        """Return the apVisitSum path of the plan."""
        return str(
            self.load.filename(
                "VisitSum",
                plate=plan["plateid"],
                mjd=plan["mjd"],
                field=plan.get("field", ""),
            )
        )

    def visit_product_options(
        self, plan: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Product-writing options, with apload-based apVisit file names."""
        options = super().visit_product_options(plan)

        def visit_filename(fiber: int, object_id: str) -> str:
            """apVisit base file name of one fiber and object."""
            path = self._product_filename(
                "Visit",
                plate=plan["plateid"],
                mjd=plan["mjd"],
                fiber=fiber,
                field=plan.get("field", ""),
                reduction=object_id,
            )
            return Path(str(path)).name

        options["visit_filename"] = visit_filename
        return options

    def write_visit_products(self, *args: Any, **kwargs: Any) -> Any:
        """Write the visit products and remember the result for later stages.
        """
        result = super().write_visit_products(*args, **kwargs)
        self._last_products = result
        return result

    def build_visit_rows(
        self,
        *,
        plan: Mapping[str, Any],
        plugmap: Any,
        object_indices: np.ndarray,
        survey: str,
        nframes: int,
        relflux: np.ndarray,
    ) -> Table:
        """The ``visitstr`` rows of ap1dvisit.pro, in its 80-column layout."""
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from ...utils import bitmask

        fiberdata = self.fiber_data(plugmap)
        names = [name for name, _ in VISITSTR_FIELDS]
        lookup = {str(n).lower(): n for n in (getattr(fiberdata, "colnames", None)
                                               or fiberdata.dtype.names)}
        programname = ""
        for key in ("programname", "PROGRAMNAME"):
            value = plugmap.get(key) if isinstance(plugmap, Mapping) else getattr(plugmap, key, None)
            if value is not None:
                programname = str(np.atleast_1d(value)[0]).strip()
                break
        files_by_fiber: dict[int, str] = {}
        if self._last_products is not None:
            for filename in self._last_products.visit_files:
                try:
                    files_by_fiber[int(Path(filename).stem.rsplit("-", 1)[-1])] = filename
                except ValueError:
                    pass
        starmask = bitmask.StarBitMask()
        rows = []
        for index in np.asarray(object_indices, dtype=int):
            row = fiberdata[index]
            values = {name: default for name, default in VISITSTR_FIELDS}
            # STRUCT_ASSIGN,objdata[istar],visitstr,/nozero
            for name in names:
                if name in lookup:
                    item = row[lookup[name]]
                    if isinstance(item, (bool, np.bool_)):
                        item = "T" if item else "F"
                    values[name] = item
            fiber = int(records.optional_field(row, "fiberid"))
            obj = str(records.optional_field(row, "tmass_style", "")).strip()
            filename = files_by_fiber.get(fiber)
            if filename is None:
                filename = str(self._product_filename(
                    "Visit", plate=plan["plateid"], mjd=plan["mjd"], fiber=fiber,
                    field=plan.get("field", ""), reduction=obj))
            header = fits.getheader(filename, 0)
            if "gaia_sourceid" in lookup and str(values["gaia_sourceid"]).strip() == "":
                values["gaia_sourceid"] = -1
            coord = SkyCoord(float(values["ra"]) * u.deg, float(values["dec"]) * u.deg,
                             frame="fk5", equinox="J2000")
            # aploadvisit.pro: str.visitflag = sxpar(head,'VISITFLG')
            visitflag = int(header.get("VISITFLG", header.get("STARFLAG", 0)))
            values.update(
                apogee_id=obj,
                target_id=str(records.optional_field(row, "object", "")).strip(),
                file=Path(filename).name,
                uri=os.path.relpath(filename, os.environ.get("MWM_ROOT", "/")),
                apred_vers=self.apred,
                fiberid=fiber,
                plate=str(plan["plateid"]).strip(),
                field=str(plan.get("field", "")).strip(),
                design=str(plan.get("designid", -999)).strip(),
                exptime=float(header.get("EXPTIME", 0.0)),
                nframes=int(nframes),
                mjd=int(plan["mjd"]),
                telescope=self.telescope,
                glon=float(coord.galactic.l.deg),
                glat=float(coord.galactic.b.deg),
                apogee_target1=records.optional_field(row, "target1", 0),
                apogee_target2=records.optional_field(row, "target2", 0),
                apogee_target3=records.optional_field(row, "target3", 0),
                apogee_target4=records.optional_field(row, "target4", 0),
                survey=survey,
                programname=programname,
                dateobs=str(header.get("DATE-OBS", "")),
                jd=float(header.get("JD-MID", header.get("JD", 0.0))),
                snr=float(header.get("SNR", 0.0)),
                relflux=float(header.get("RELFLUX", 1.0)),
                mtpflux=float(header.get("MTPFLUX", 1.0)),
                visitflag=visitflag,
                visitflags=starmask.getname(visitflag),
            )
            if int(plan["plateid"]) >= 15000:
                values["targflags"] = bitmask.targflags(
                    int(values["sdssv_apogee_target0"]), 0, 0, 0, survey="sdss5")
            else:
                values["targflags"] = bitmask.targflags(
                    int(values["apogee_target1"]), int(values["apogee_target2"]),
                    int(values["apogee_target3"]), int(values["apogee_target4"]),
                    survey=survey.lower())
            rows.append(values)
        table = Table()
        for name, default in VISITSTR_FIELDS:
            column = [r[name] for r in rows]
            if isinstance(default, str):
                table[name.upper()] = np.asarray([str(v).strip() for v in column] or [""])[:len(rows)]
            else:
                table[name.upper()] = np.asarray(column, dtype=np.asarray(default).dtype) \
                    if rows else np.zeros(0, dtype=np.asarray(default).dtype)
        return table

    def write_visit_summary(
        self,
        filename: str,
        rows: Any,
        *,
        plan: Mapping[str, Any],
        source_frame: Any,
    ) -> None:
        """apVisitSum file, plus the visit row as HDU 11 of each apVisit."""
        import getpass, platform, time as _time
        source = getattr(getattr(source_frame, "chipa", None), "header", None) or fits.Header()
        header = fits.Header()
        header["PLATEID"] = int(plan["plateid"])
        header["MJD"] = int(plan["mjd"])
        header["EXPTIME"] = (source.get("EXPTIME", 0.0), "Total visit exptime per dither pos")
        for key, comment in (("JD-MID", " JD at midpoint of visit"),
                             ("UT-MID", " Date at midpoint of visit")):
            if key in source:
                header[key] = (source[key], comment)
        header["NCOMBINE"] = int(source.get("NCOMBINE", 1))
        if "NPAIRS" in source:
            header["NPAIRS"] = (source["NPAIRS"], " Number of dither pairs combined")
        header["V_APRED"] = (plan.get("software_version", ""), "apogee software version")
        header["APRED"] = (self.apred, "apogee reduction version")
        lead = "AP1DVISIT: "
        header.add_history(lead + _time.ctime())
        header.add_history(lead + f"{getpass.getuser()} on {platform.node()}")
        header.add_history(lead + f"Python {platform.python_version()}")
        nrows = 0 if rows is None else len(rows)
        header.add_history(lead + f"apVisit information for {nrows} Spectra")
        table = Table(rows)
        hdul = fits.HDUList([fits.PrimaryHDU(header=header), fits.table_to_hdu(table)])
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        hdul.writeto(filename, overwrite=True)
        # MWRFITS,visitstr,visitfile: append each row to its apVisit file
        directory = Path(str(plan.get("visit_directory", Path(filename).parent)))
        for irow in range(nrows):
            visitfile = directory / str(table["FILE"][irow])
            if not visitfile.exists():
                continue
            with fits.open(visitfile, mode="update") as visit:
                hdu = fits.BinTableHDU(table[irow:irow + 1])
                if len(visit) > 11:
                    visit[11] = hdu
                else:
                    visit.append(hdu)

    def ingest_visits(self, rows: Any) -> None:
        """Load the apVisitSum rows into the apogee_drp.visit table (IDL
        DBINGEST_VISIT) when ingesting is enabled.
        """
        if self._visit_ingester is not None:
            self._visit_ingester(rows)
        elif self.ingest:
            # Same as IDL DBINGEST_VISIT: load the apVisitSum rows into
            # the apogee_drp.visit table.
            from ...database import apogeedb

            db = apogeedb.DBSession()
            try:
                db.ingest("visit", rows)
            finally:
                db.close()

    def write_tellstar_summary(
        self, plan: Mapping[str, Any], tellstars: Sequence[Any]
    ) -> None:
        """Write the apTellstar file of the plan, if any telluric stars were
        fit.
        """
        if not tellstars:
            return
        filename = str(
            self.load.filename(
                "Tellstar",
                plate=plan["plateid"],
                mjd=plan["mjd"],
                field=plan.get("field", ""),
            )
        )
        tables = [Table({str(key): np.asarray(value).reshape(
                        (1,) + np.asarray(value).shape)
                        for key, value in item.items()})
                  for item in tellstars]
        combined = tables[0] if len(tables) == 1 else vstack(tables)
        from .io import idl_table
        combined = idl_table(combined)
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        combined.write(filename, overwrite=True)
