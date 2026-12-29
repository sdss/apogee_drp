"""The settings and file names of one visit, read once from its apPlan file.

:class:`Visit` gathers everything :func:`apogee_drp.apred.ap1dvisit.ap1dvisit`
needs to know about a plan: the plate, MJD and field, the exposures, the
calibration IDs, the survey, and every input and output file name.  The
reduction steps take a ``Visit`` (or plain values from it) instead of the raw
plan dictionary, so each step's inputs are visible in its call.

File names come from :class:`apogee_drp.utils.apload.ApLoad`, so they follow
``$APOGEE_REDUX`` and the reduction version (``apred``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHIPS = ("a", "b", "c")

#: Plate types ap1dvisit reduces.  Other plans are skipped.
ALLOWED_PLATE_TYPES = {"normal", "twilight", "sky", "single", "cal"}
#: Plate types that get sky subtraction, telluric correction and combination.
FULL_REDUCTION_TYPES = {"normal", "single", "twilight"}
#: First MJD of the FPS era (robotic fiber positioner).
FPS_START_MJD = 59556


def _skysub(value: Any) -> str:
    """Sky-subtraction method of a plan: its ``skysub`` keyword if set,
    else the pipeline setting (:func:`apogee_drp.skysub_method`)."""
    from ... import SKYSUB_METHODS, skysub_method
    if value is None or not str(value).strip():
        return skysub_method()
    value = str(value).strip().lower()
    if value not in SKYSUB_METHODS:
        raise ValueError(f"plan skysub must be one of {SKYSUB_METHODS}, not {value!r}")
    return value


def _gitvers() -> str:
    """Version string of the installed apogee_drp code, or ``""``."""
    try:
        from ...utils.plan import getgitvers

        return getgitvers()
    except Exception:
        return ""


@dataclass
class Visit:
    """One visit: the contents of an apPlan file plus derived settings.

    Make one with :meth:`from_planfile`.

    Attributes
    ----------
    planfile : str
        The apPlan file.
    plan : dict
        The plan as loaded by :func:`apogee_drp.utils.plan.load`.
    load : ApLoad
        File-name helper for this reduction version and telescope.
    apred, telescope : str
        Reduction version (e.g. ``"daily"``) and telescope (e.g.
        ``"apo25m"``).
    mjd, plateid : int
        MJD of the visit and plate (or FPS configuration) ID.
    field : str
        Field name.
    platetype : str
        ``"normal"``, ``"single"``, ``"twilight"``, ``"sky"`` or ``"cal"``,
        lower case.
    exposures : list
        The plan's ``APEXP`` entries, one per exposure.
    waveid, lsfid, fluxid : int
        Calibration IDs from the plan (``fluxid`` 0 means none).
    survey : str
        ``"mwm"`` for SDSS-V plates/configurations, else ``"apogee"``
        (unless the plan sets ``survey``).
    fps : bool
        True from MJD 59556 on (FPS era).
    force : bool
        Push through sky and telluric problems (the plan's ``force``).
    software_version : str
        Pipeline version recorded in the headers.
    designid : str
        Design ID, for the visit summary.
    dither_shift_mode : str
        ``"xcorr"`` (default) or ``"lines"``: how dither shifts are measured.
    dither_object_spectra : bool
        Measure dither shifts on object spectra instead of sky lines.
    starfitopt : int
        Telluric-star fitting option passed to the telluric correction.
    skysub : str
        Sky-subtraction method (:func:`.sky.sky_subtract` ``method``): the
        plan's ``skysub`` keyword, else :func:`apogee_drp.skysub_method`.
    """

    planfile: str
    plan: dict
    load: Any
    apred: str
    telescope: str
    mjd: int
    plateid: int
    field: str
    platetype: str
    exposures: list
    waveid: int
    lsfid: int
    fluxid: int = 0
    survey: str = "apogee"
    fps: bool = False
    force: bool = False
    software_version: str = ""
    designid: str = "-999"
    dither_shift_mode: str = "xcorr"
    dither_object_spectra: bool = False
    starfitopt: int = 1
    skysub: str = "nearest"

    @classmethod
    def from_planfile(
        cls,
        planfile: str | Path,
        *,
        apred: str | None = None,
        telescope: str | None = None,
        load: Any = None,
        force: bool | None = None,
        verbose: bool = False,
    ) -> "Visit":
        """Read an apPlan file and work out the visit settings.

        Parameters
        ----------
        planfile : str or Path
            The apPlan file (yaml or par).
        apred, telescope : str, optional
            Reduction version and telescope.  Default: the plan's
            ``apred_vers`` and ``telescope``.
        load : ApLoad, optional
            File-name helper to use.  Default: a new
            ``ApLoad(apred, telescope)``.
        force : bool, optional
            Override the plan's ``force`` setting.
        verbose : bool, optional
            Passed to the plan loader and ApLoad.

        Returns
        -------
        visit : Visit
        """
        from ...utils import plan as plan_utils

        plan = dict(plan_utils.load(str(planfile), verbose=verbose))
        apred = str(apred or plan.get("apred_vers"))
        telescope = str(telescope or plan.get("telescope"))
        if load is None:
            from ...utils.apload import ApLoad

            load = ApLoad(apred=apred, telescope=telescope, verbose=verbose)
        mjd = int(plan["mjd"])
        plateid = int(plan["plateid"])
        survey = plan.get("survey")
        if survey is None:
            survey = "mwm" if plateid >= 15000 or plateid == 0 else "apogee"
        return cls(
            planfile=str(planfile),
            plan=plan,
            load=load,
            apred=apred,
            telescope=telescope,
            mjd=mjd,
            plateid=plateid,
            field=str(plan.get("field", plan.get("fieldid", "")) or ""),
            platetype=str(plan.get("platetype", "normal")).strip().lower(),
            exposures=list(plan["APEXP"]),
            waveid=int(plan["waveid"]),
            lsfid=int(plan["lsfid"]),
            fluxid=int(plan.get("fluxid", 0) or 0),
            survey=str(survey),
            fps=mjd >= FPS_START_MJD,
            force=bool(plan.get("force", False) if force is None else force),
            software_version=str(plan.get("gitvers", "") or _gitvers()),
            designid=str(plan.get("designid", -999)).strip(),
            dither_shift_mode=str(plan.get("dither_shift_mode", "xcorr")).lower(),
            dither_object_spectra=bool(plan.get("dither_object_spectra", False)),
            starfitopt=int(plan.get("starfitopt", 1)),
            skysub=_skysub(plan.get("skysub")),
        )

    # ------------------------------------------------------------------
    # Plate type
    # ------------------------------------------------------------------
    @property
    def single(self) -> bool:
        """True for a single-fiber (1-m) visit."""
        return self.platetype == "single"

    @property
    def full_reduction(self) -> bool:
        """True if the exposures get sky, telluric and combination steps."""
        return self.platetype in FULL_REDUCTION_TYPES

    # ------------------------------------------------------------------
    # File names
    # ------------------------------------------------------------------
    @staticmethod
    def frame_number(exposure: Any) -> str:
        """Eight-digit frame number of a plan ``APEXP`` entry."""
        try:
            number = exposure["name"]
        except (KeyError, IndexError, TypeError, ValueError):
            number = exposure
        return f"{int(number):08d}"

    def _chip_files(self, kind: str, **kwargs: Any) -> list[str]:
        """The three chip file names of product ``kind``."""
        names = self.load.filename(kind, chip=list(CHIPS), **kwargs)
        return [str(names[chip]) for chip in CHIPS]

    def _plate_kwargs(self) -> dict:
        """Keywords that place a plate-level product in its directory."""
        return {"plate": self.plateid, "mjd": self.mjd, "field": self.field}

    def oned_files(self, framenum: str) -> list[str]:
        """ap1D files (a, b, c) of an exposure."""
        return self._chip_files("1D", num=int(framenum))

    def cframe_files(self, framenum: str) -> list[str]:
        """apCframe files (a, b, c) of an exposure."""
        return self._chip_files("Cframe", num=int(framenum), **self._plate_kwargs())

    @property
    def plate_files(self) -> list[str]:
        """apPlate files (a, b, c) of the visit."""
        return self._chip_files("Plate", **self._plate_kwargs())

    @property
    def plate_dir(self) -> str:
        """Directory of the visit products (apPlate, apVisit, ...)."""
        return str(self.load.filename(
            "Plate", chip="a", directory=True, **self._plate_kwargs()))

    @property
    def plots_dir(self) -> str:
        """``plots/`` subdirectory of :attr:`plate_dir`."""
        return str(Path(self.plate_dir) / "plots")

    @property
    def visitsum_file(self) -> str:
        """apVisitSum file of the visit."""
        return str(self.load.filename("VisitSum", **self._plate_kwargs()))

    @property
    def tellstar_file(self) -> str:
        """apTellstar file of the visit."""
        return str(self.load.filename("Tellstar", **self._plate_kwargs()))

    def visit_file(self, fiber: int, apogee_id: str) -> str:
        """apVisit file of one fiber (full path)."""
        kwargs = dict(self._plate_kwargs(), fiber=fiber, reduction=apogee_id)
        if hasattr(self.load, "allfile"):
            return str(self.load.allfile("Visit", download=False, **kwargs))
        return str(self.load.filename("Visit", **kwargs))

    @property
    def wave_files(self) -> list[str]:
        """Wavelength-solution files (a, b, c).

        A ``waveid`` below 10000000 is an MJD: the daily solution
        (apWave-MJD) is used.  Otherwise it is an exposure number (apWave).
        """
        product = "dailywave" if self.waveid < 10000000 else "wave"
        files = list(self.load.product_files(product, self.waveid))
        if len(files) != 3:
            raise ValueError(f"{product} {self.waveid} resolved to {len(files)} files")
        return [str(f) for f in files]

    @property
    def lsf_files(self) -> list[str]:
        """apLSF files (a, b, c).

        An ``lsfid`` below 10000000 is an MJD: the night's DailyLSF
        (apLSF-MJD) is used.  Otherwise it is the reference LSF's exposure
        number.
        """
        if self.lsfid < 10000000:
            files = list(self.load.product_files("dailylsf", self.lsfid))
            if len(files) != 3:
                raise ValueError(f"dailylsf {self.lsfid} resolved to {len(files)} files")
            return [str(f) for f in files]
        return self._chip_files("LSF", num=self.lsfid)

    @property
    def telluric_files(self) -> list[str]:
        """Pre-convolved telluric model files (a, b, c) for WAVEID-LSFID."""
        tellid = f"{self.waveid}-{self.lsfid}"
        files = list(self.load.product_files("telluric", tellid))
        if len(files) != 3:
            raise ValueError(f"Telluric product {tellid} resolved to {len(files)} files")
        return [str(f) for f in files]

    @property
    def flux_file(self) -> str | None:
        """apFlux file (chip b) of ``fluxid``, or None if there is none."""
        if self.fluxid == 0:
            return None
        return str(self.load.filename("Flux", chip="b", num=self.fluxid))
