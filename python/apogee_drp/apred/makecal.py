"""Build APOGEE calibration products: the Python version of IDL ``makecal``.

This is the calibration entry point of the pipeline, next to ``ap3d``,
``ap2d`` and ``ap1dvisit``.  The command-line ``makecal`` script (and so
every makecal Slurm job of mkmastercals/runcals) calls :func:`makecal` or
:func:`makecal_batch` here; ``ap3d`` calls it to make missing calibrations.
The code that actually builds each product lives in
:mod:`apogee_drp.apred.cal` (see that package for the list of modules).

What :func:`makecal` does
-------------------------
1. Reads the master calibration file (``$APOGEE_DRP_DIR/data/cal/
   apogee-n.par`` or ``apogee-s.par``, with :func:`~.cal.index.readcal`) and
   bundles it, the :class:`~apogee_drp.utils.apload.ApLoad` and the options
   into one :class:`CalibrationContext`.
2. Decides what to build.  By default only the requested product, and
   nothing if its files all exist (unless ``clobber``), as makecal.pro.
   With ``dependencies=True`` it first asks
   :class:`~.cal.dependencies.CalibrationDependencyResolver` for every
   missing prerequisite and builds those first, level by level.
3. Builds each product with the *builder* registered for its type (the
   functions ``dark()``, ``flat()``, ``psf()``, ... at the end of this
   file).  A builder reads its row of the master file and the calibration
   IDs valid on the product's MJD (``getcal``), then calls the real
   ``build_*`` function in :mod:`apogee_drp.apred.cal`, e.g.
   :func:`~.cal.dark.build_dark`.

:func:`makecal_batch` is makecal.pro's ID=1 mode: it builds every entry of
one type in the master file (optionally only one MJD's, every nskip-th).

Layout of this file
-------------------
1. The builder registry (:func:`calibration_builder`, :data:`BUILDERS`)
2. :class:`CalibrationContext`: everything a builder needs
3. Making the context from makecal's arguments
4. Running builders: one product, or a dependency graph
5. :func:`makecal`
6. The ID=1 batch mode (:func:`batch_names`, :func:`makecal_batch`)
7. The builders, one per calibration type: master calibrations, then
   daily ones

The builders import their ``build_*`` function when they run, so importing
this module stays quick and loads none of the builder modules.

Examples
--------
>>> from apogee_drp.apred import makecal
>>> makecal.makecal("dark", 53540002, apred="daily", telescope="apo25m")   # doctest: +SKIP
>>> makecal.makecal_batch("wave", apred="daily", telescope="apo25m",      # doctest: +SKIP
...                       mjd=61398)
>>> cals = makecal.getcal(calfile, 61398)      # IDs valid on a night  # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Mapping

import numpy as np

from .cal.index import getcal, getnums, readcal
from .cal.dependencies import (
    CalibrationDependencyResolver,
    CalibrationGraph,
)

# The build_* functions are imported inside each builder below, when that
#  product is built, so that importing this module does not load every
#  builder module (and astropy, numba, Doppler, ...) and a problem in one
#  builder module cannot stop the others from running.


__all__ = [
    "BUILDERS", "BuilderSpec", "CalibrationContext",
    "calibration_builder", "makecal", "makecal_batch", "batch_names",
    "getcal", "getnums", "readcal",
]


# ========================================================================
# 1) The builder registry
#   Each builder function below is registered with @calibration_builder(type),
#   which puts it in BUILDERS; makecal() looks the type up there.
# ========================================================================


BuilderFunction = Callable[[str, "CalibrationContext"], None]


@dataclass(frozen=True)
class BuilderSpec:
    """Registered implementation and data-model root for one product type."""
    caltype: str
    function: BuilderFunction


BUILDERS: dict[str, BuilderSpec] = {}


def calibration_builder(caltype: str):
    """Register a function that builds one calibration product."""
    kind = caltype.lower()

    def register(function: BuilderFunction) -> BuilderFunction:
        """Record ``function`` as the builder of this calibration type and
        return it unchanged.
        """
        if kind in BUILDERS:
            raise ValueError(f"A builder is already registered for {kind!r}")

        BUILDERS[kind] = BuilderSpec(
            caltype=kind,
            function=function,
        )
        return function

    return register


# ========================================================================
# 2) CalibrationContext: everything a builder needs
#   One object instead of many keyword arguments: the loader, the master
#   file and its tables, and the options.  It also has the lookups builders
#   share: row(), frames(), mjd(), calibrations() and calid().
# ========================================================================

@dataclass
class CalibrationContext:
    """Shared, typed state used by calibration builders."""

    load: Any
    calfile: str
    allcaldict: Mapping[str, np.ndarray | None]
    clobber: bool = False
    unlock: bool = False
    verbose: bool = False
    psfid: Any = None
    modelpsf: Any = None
    nofit: bool = False
    full: bool = False
    newwave: bool = False
    doplot: bool = False
    dependencies: bool = False
    return_graph: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def apred(self) -> str:
        """Reduction version of the loader."""
        return self.load.apred

    @property
    def telescope(self) -> str:
        """Telescope of the loader."""
        return self.load.telescope

    def option(self, name: str, default=None):
        """Return a named standard or extra builder option."""

        if hasattr(self, name):
            return getattr(self, name)
        return self.extra.get(name, default)

    def dependency_options(self) -> dict[str, Any]:
        """Return options that can change dependency selection."""

        options = dict(self.extra)
        options.update({
            "psfid": self.psfid,
            "modelpsf": self.modelpsf,
        })
        return options

    @staticmethod
    def _same_name(left, right) -> bool:
        """True if two calibration names match, numerically when both are
        integers.
        """
        left, right = str(left).strip(), str(right).strip()
        try:
            return int(left) == int(right)
        except ValueError:
            return left == right

    def row(self, caltype: str, name, *, required: bool = True):
        """Return the last matching master-calibration table row."""

        table = self.allcaldict.get(caltype)
        if table is not None and table.dtype.names and "name" in table.dtype.names:
            matches = [
                row for row in table
                if self._same_name(row["name"], name)
            ]
            if matches:
                return matches[-1]
        if required:
            raise KeyError(f"No {caltype!r} calibration entry named {name!r}")
        return None

    def frames(self, caltype: str, name, field_name: str = "frames") -> list[int]:
        """Return exposure IDs stored in a calibration-table field."""

        frames = getnums(str(self.row(caltype, name)[field_name]))
        if not frames:
            raise ValueError(f"{caltype}:{name} has no frames in {field_name!r}")
        return frames

    def mjd(self, exposure) -> int:
        """Calibration MJD (``load.cmjd``) of an exposure or the first of a
        list.
        """
        return int(self.load.cmjd(int(np.atleast_1d(exposure)[0])))

    def calibrations(self, mjd: int) -> dict[str, Any]:
        """Calibration IDs for an MJD, under both ``dark`` and ``darkid`` keys.

        ``getcal`` returns the bare cal-table names (``dark``, ``sparse``,
        ...), while the builders ask for ``darkid``, ``sparseid``, ....
        Purely numeric IDs are returned as ints.
        """
        calibrations = getcal(self.calfile, int(mjd))
        # Add "darkid" for "dark" etc., and make numeric IDs ints
        for key in list(calibrations.keys()):
            value = calibrations[key]
            if isinstance(value, str) and value.strip().isdigit():
                value = int(value)
                calibrations[key] = value
            if not key.endswith("id") and key + "id" not in calibrations:
                calibrations[key + "id"] = value
        return calibrations

    @staticmethod
    def calid(calibrations: Mapping[str, Any], *names: str, default=None):
        """Return the first available spelling of a calibration ID."""

        for name in names:
            value = calibrations.get(name)
            if value not in (None, 0, "0", ""):
                return value
        return default


# ========================================================================
# 3) Making the context from makecal's arguments
# ========================================================================

def _context_from_arguments(apred, telescope, options) -> CalibrationContext:
    """Construct a context while preserving the legacy ``makecal`` API."""

    values = dict(options)
    # The loader: given, or made from apred and telescope
    load = values.pop("load", None)
    if load is None:
        if apred is None or telescope is None:
            raise ValueError("Provide either load or both apred and telescope")
        from ..utils.apload import ApLoad

        load = ApLoad(apred=apred, telescope=telescope)

    # The master calibration file: given, or the instrument's default
    calfile = values.pop("calfile", None)
    if not calfile:
        drp_dir = os.environ.get("APOGEE_DRP_DIR")
        if not drp_dir:
            raise EnvironmentError(
                "APOGEE_DRP_DIR must be set when calfile is not supplied"
            )
        calfile = os.path.join(drp_dir, "data", "cal", load.instrument + ".par")

    # Its tables: given (to avoid reading the file again), or read now
    allcaldict = values.pop("allcaldict", None)
    if allcaldict is None:
        allcaldict = readcal(calfile)

    # The PSF library is no longer used for calibrations: say so rather
    #  than ignore the option
    if values.pop("librarypsf", False):
        raise ValueError(
            "librarypsf is no longer supported: calibrations are extracted "
            "with the model PSF (or psfid/modelpsf)")

    # The standard options get their own context fields; anything else
    #  goes to context.extra (read with context.option())
    standard = {}
    for key, default in (
        ("clobber", False), ("unlock", False), ("verbose", False),
        ("psfid", None), ("modelpsf", None),
        ("nofit", False), ("full", False), ("newwave", False),
        ("doplot", False), ("dependencies", False),
        ("return_graph", False),
    ):
        standard[key] = values.pop(key, default)

    return CalibrationContext(
        load=load, calfile=calfile, allcaldict=allcaldict,
        extra=values, **standard,
    )


# ========================================================================
# 4) Running builders
#   _run_requested_calibration builds one product (the default);
#   _run_calibration_graph builds a product and its missing prerequisites
#   (dependencies=True).  Both hand each product to _run_node, which calls
#   its builder.
# ========================================================================

def _product_exists(context: CalibrationContext, node) -> bool:
    """Return whether the complete logical calibration product exists."""
    return context.load.product_exists(
        node.caltype,
        node.name,
    )

def _report_existing(context, node):
    """In verbose mode, report that a calibration product already exists."""
    if context.verbose:
        filenames = context.load.product_files(node.caltype, node.name)
        print(
            f" {node.caltype} product already made: "
            f"{len(filenames)} files"
        )

def _run_calibration_graph(
    name, caltype: str, context: CalibrationContext
) -> CalibrationGraph:
    """Resolve and execute a calibration dependency graph."""

    resolver = CalibrationDependencyResolver(
        context.allcaldict,
        context.load,
        exists=(None if context.clobber else
                lambda node: _product_exists(context, node)),
        options=context.dependency_options(),
    )
    # Every product needed, with the ones already there marked existing
    graph = resolver.resolve([(caltype, name)])
    for node in sorted(graph.existing):
        _report_existing(context, node)
    # Build the missing ones, prerequisites first: each level only needs
    #  products from the levels before it
    for level in graph.topological_levels(missing_only=True):
        for node in level:
            _run_node(node, context)
    return graph


def _run_node(node, context: CalibrationContext) -> None:
    """Dispatch one resolved node to its registered builder."""

    kind = node.caltype
    spec = BUILDERS.get(kind)
    if spec is None:
        raise ValueError(f"No builder is registered for {node.caltype!r}")
    if context.verbose:
        print(f"makecal {kind}: {node.name}")
    spec.function(node.name, context)


def _run_requested_calibration(
    name, caltype: str, context: CalibrationContext
) -> CalibrationGraph:
    """Build only the requested product, without resolving prerequisites."""

    node = CalibrationDependencyResolver.node(caltype, name)
    if node is None:
        raise ValueError(f"Invalid calibration name {name!r}")
    graph = CalibrationGraph(roots={node}, dependencies={node: set()})
    if not context.clobber and _product_exists(context, node):
        graph.existing.add(node)
        _report_existing(context, node)
        return graph
    _run_node(node, context)
    return graph


# ========================================================================
# 5) makecal()
# ========================================================================

def makecal(caltype, name, apred=None, telescope=None, **options):
    """Build one APOGEE calibration product, optionally with its prerequisites.

    This is the Python version of IDL ``makecal.pro`` and the main entry
    point for making calibrations.  The command-line ``makecal`` script
    calls it for every type listed below (use ``makecal --idl`` to force
    the IDL version).

    What it does:

    1. Reads the master calibration file (``$APOGEE_DRP_DIR/data/cal/
       <instrument>.par``, e.g. ``apogee-n.par``) unless ``allcaldict`` is
       given.  This file lists the frames and settings of every master
       calibration (dark, flat, bpm, sparse, multiwave, lsf, ...) and,
       per MJD range, which calibration IDs to use.
    2. Works out what to build.  By default only the requested product is
       built, and it is skipped if all its files already exist (unless
       ``clobber``).  With ``dependencies=True`` it resolves the full
       prerequisite graph (e.g. a flux cal needs a dark, flat, PSF, wave
       and littrow) with :class:`~.dependencies.CalibrationDependencyResolver`
       and builds the missing products in dependency order.
    3. Builds each product with its registered builder.  The builder looks
       up the frames and the calibration IDs valid at the product's MJD
       (via ``getcal``) and calls the matching ``build_*`` function, e.g.
       :func:`~.dark.build_dark`, :func:`~.flat.build_flat`,
       :func:`~.psfcal.build_psf` or :func:`~.wavecal.build_dailywave`.

    Parameters
    ----------
    caltype : str
        Calibration type to build (case-insensitive):

        - Master calibrations, listed in the master calibration file:
          ``"detector"`` (apDetector), ``"dark"`` (apDark), ``"flat"``
          (apFlat), ``"bpm"`` (apBPM), ``"fiber"`` (fiber traces),
          ``"sparse"`` (apSparse),
          ``"modelpsf"`` (apPSFModel), ``"littrow"`` (apLittrow),
          ``"persist"`` (apPersist mask), ``"persistmodel"``
          (apPersistModel, the trap model of the persistence correction:
          only checked, see :func:`persistmodel`),
          ``"response"`` (apResponse), ``"multiwave"`` (apWave from
          several nights of arcs) and ``"lsf"`` (apLSF).
        - Daily calibrations, made from a single night's exposures:
          ``"psf"`` (traces and PSF of a dome flat: apPSF, apEPSF and
          apETrace, or one merged apPSF per chip when
          ``APOGEE_PSF_MERGED`` is set; see :mod:`~apogee_drp.apred.psffile`),
          ``"flux"`` (apFlux), ``"wave"`` (arc wavelength solution),
          ``"dailywave"`` (apWave for an MJD), ``"fpi"`` (apWaveFPI),
          ``"dailylsf"`` (apLSF for an MJD: the reference LSF with the
          night's width) and ``"telluric"`` (apTelluric).
        - Not made by makecal: the nightly persistence history,
          apHist-<chip>-<mjd> and one apTrapState per exposure.  The
          ``hist`` step of the daily run (before ``3d``) makes them with
          ``bin/makehist`` (:func:`~.cal.history.build_history`), for the
          chips that have a trap model.
    name : int or str
        Which product of that type to build.  For most types this is the
        calibration ID, which is the exposure number of the first frame
        (e.g. ``40740001``).  For ``"dailywave"`` and ``"dailylsf"`` it is
        the MJD.  For
        ``"modelpsf"`` and ``"telluric"`` it can be a string name.  Master
        calibration types must have a row with this name in the master
        calibration file.  ``"wave"`` uses the row if there is one and
        otherwise treats ``name`` as a single arc exposure.
    apred : str, optional
        Reduction version, e.g. ``"daily"`` or ``"1.3"``.  Required unless
        ``load`` is given.
    telescope : str, optional
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Required unless
        ``load`` is given.
    **options
        Keyword options.  Unknown names are passed on to the dependency
        resolver.  The standard ones are:

        load : ApLoad, optional
            Existing :class:`apogee_drp.utils.apload.ApLoad` to use instead
            of making one from ``apred`` and ``telescope``.
        calfile : str, optional
            Path of the master calibration file.  Default
            ``$APOGEE_DRP_DIR/data/cal/<instrument>.par``.  The environment
            variable must be set if this is not given.
        allcaldict : dict, optional
            Already-read master calibration tables (the output of
            ``readcal(calfile)``), to avoid reading the file again.
        clobber : bool
            Rebuild the requested product even if it exists.  Default
            False.  With ``dependencies=True``, prerequisites are also
            rebuilt.  A few builders (modelpsf, multiwave, lsf) make their
            own missing inputs and never clobber those.
        unlock : bool
            Remove stale lock files before building.  Default False.
        verbose : bool
            Print what is being built and progress messages.  Default
            False.
        dependencies : bool
            Build all missing prerequisites first.  Default False, which
            matches ``makecal.pro``: the prerequisites must already exist.
        psfid : int
            For ``"flux"``, ``"wave"``, ``"dailywave"`` and ``"fpi"``: use
            this PSF calibration for extraction instead of the model PSF in
            the master calibration file.
        modelpsf : int or str
            For the same types: use this model PSF for extraction.
        nofit : bool
            For ``"wave"`` and ``"dailywave"``: only measure the arc lines
            (write apLines files) and skip the wavelength fit.  Default
            False.
        full, newwave : bool
            For ``"lsf"``: as the IDL ``mklsf`` /full and /newwave flags.
            Default False.
        doplot : bool
            Make extra diagnostic plots for ``"wave"`` and ``"lsf"``.
            Default False.
        wing : {"free", "table", "measure"}
            For ``"lsf"``: how the LSF wing is set (see
            :func:`~apogee_drp.apred.cal.lsf.build_lsf`).  ``"measure"`` uses
            the era's multiwave arcs and the sky fibers of OBJECT exposures on
            the arc nights.  Default ``"free"``.
        lsffpi : bool
            For ``"lsf"``: fit the FPI exposure of the calibration row
            (``fpiid``) together with the airglow lines.  Default: only when
            DailyLSF is switched on.  LCO references need it: the airglow
            lines alone constrain only about 30 of the 300 fibers.
        nproc : int
            For ``"dailywave"`` and ``"multiwave"``: processes for the
            row fits of :func:`~apogee_drp.apred.wave.wavecal`.  Default 1.
            (``"dailylsf"`` and ``"lsf"`` default to ``SLURM_CPUS_ON_NODE``.)
        return_graph : bool
            Return the dependency graph (see Returns).  Default False.

    Returns
    -------
    graph : CalibrationGraph or None
        None by default, as in ``makecal.pro``.  With
        ``return_graph=True``, the resolved
        :class:`~.dependencies.CalibrationGraph`: its ``roots`` are the
        requested product, ``existing`` the products that were already
        there, and ``dependencies`` the edges between products.

    Raises
    ------
    ValueError
        If ``caltype`` is not supported, ``name`` is not valid for that
        type, or neither ``load`` nor both ``apred`` and ``telescope`` are
        given.
    KeyError
        If a master calibration type has no row named ``name``.
    EnvironmentError
        If ``calfile`` is not given and ``APOGEE_DRP_DIR`` is not set.
    RuntimeError
        For ``"persistmodel"`` when its files do not exist (makecal cannot
        fit a trap model yet; see :func:`persistmodel`).

    See Also
    --------
    apogee_drp.apred.cal.dependencies.calibration_dependency_tree :
        Show what a product depends on without building anything.

    Examples
    --------
    Build one dark, assuming nothing else is needed:

    >>> from apogee_drp.apred.makecal import makecal
    >>> makecal("dark", 40740001, apred="daily", telescope="apo25m",   # doctest: +SKIP
    ...         verbose=True)

    Build the daily wavelength solution for MJD 61377, first making any
    missing calibrations it needs:

    >>> graph = makecal("dailywave", 61377, apred="daily",   # doctest: +SKIP
    ...                 telescope="apo25m", dependencies=True,
    ...                 return_graph=True)
    >>> sorted(graph.existing)          # products that were already there   # doctest: +SKIP
    """

    # 1. Check the type, and make the context (reads the master file)
    kind = caltype.lower()
    if kind not in BUILDERS:
        supported = ", ".join(sorted(BUILDERS))
        raise ValueError(f"Unsupported calibration type {caltype!r}; use {supported}")
    context = _context_from_arguments(apred, telescope, options)
    # 2-3. Build the product, with or without its missing prerequisites
    if context.dependencies:
        graph = _run_calibration_graph(name, kind, context)
    else:
        graph = _run_requested_calibration(name, kind, context)
    return graph if context.return_graph else None


# ========================================================================
# 6) The ID=1 batch mode
# ========================================================================

# Calibration types that makecal.pro builds for every entry of the master
# calibration file when called with ID=1 (e.g. ``makecal,/dark``), and the
# ones whose loop honours NSKIP.
BATCH_TYPES = ("dark", "flat", "bpm", "wave", "multiwave", "lsf")
NSKIP_TYPES = ("wave", "multiwave", "lsf")


def batch_names(caltype, allcaldict, mjd=None, nskip=1):
    """Return the entries makecal.pro's ID=1 ("all") mode builds.

    Parameters
    ----------
    caltype : str
        One of :data:`BATCH_TYPES`.
    allcaldict : mapping
        Master calibration tables from :func:`readcal`.
    mjd : int, optional
        Only entries whose first frame was taken on this MJD
        (``frames/10000 eq getnum(mjd)`` in makecal.pro).
    nskip : int, optional
        Build every ``nskip``-th selected entry (wave, multiwave and lsf
        only, as in makecal.pro). Default 1.

    Returns
    -------
    list of str
        Calibration names, in master-file order.

    Notes
    -----
    makecal.pro's flat and bpm loops index the full table with the loop
    counter instead of the selected rows (and the bpm entries have no
    frames, so its /mjd selection fails there).  Here every type builds the
    selected rows, and bpm entries are selected by their name (an exposure
    number).
    """
    kind = caltype.lower()
    if kind not in BATCH_TYPES:
        raise ValueError(f"makecal has no all-entries mode for {caltype!r}")
    table = allcaldict.get(kind)
    if table is None or len(table) == 0:
        return []
    names = []
    for row in table:
        # With mjd: keep the entries whose first frame is from that night.
        #  Exposure numbers start with (MJD - 55562), e.g. 53540002 is
        #  from MJD 55562 + 5354 = 60916.
        if mjd is not None:
            field_name = "frames" if "frames" in table.dtype.names else "name"
            frames = getnums(str(row[field_name]))
            if not frames or int(frames[0]) // 10000 != int(mjd) - 55562:
                continue
        names.append(str(row["name"]).strip())
    # Every nskip-th entry, for the types where makecal.pro honours it
    step = max(int(nskip or 1), 1) if kind in NSKIP_TYPES else 1
    return names[::step]


def makecal_batch(caltype, apred=None, telescope=None, mjd=None, nskip=1,
                  **options):
    """Build every master-file entry of one calibration type (ID=1 mode).

    Python version of makecal.pro called with an ID of 1, as in
    ``makecal --wave 1 --mjd 59000 --nskip 2`` or apred's ``cal.yaml``
    modes.  Each entry is built with :func:`makecal`; an entry that fails
    is reported and the others still run.

    Parameters
    ----------
    caltype : str
        One of :data:`BATCH_TYPES`.
    apred, telescope : str, optional
        Reduction version and telescope (or pass ``load``).
    mjd : int, optional
        Only build entries whose first frame is from this MJD.
    nskip : int, optional
        Build every ``nskip``-th entry (wave, multiwave, lsf).
    **options
        Passed to :func:`makecal`; ``calfile`` selects another master
        calibration file (makecal.pro ``file=``).

    Returns
    -------
    list of str
        Names that were processed.

    Raises
    ------
    RuntimeError
        If any entry failed, after all have been tried.
    """
    import traceback

    # Read the master file once, and pick the entries to build
    context = _context_from_arguments(apred, telescope, options)
    names = batch_names(caltype, context.allcaldict, mjd=mjd, nskip=nskip)
    print(f"makecal {caltype}: {len(names)} entries"
          + (f" for MJD {mjd}" if mjd is not None else ""))
    # Build each with makecal(), reusing the loader and tables; a failure
    #  is printed and the others still run
    options = dict(options)
    options.update(load=context.load, calfile=context.calfile,
                   allcaldict=context.allcaldict)
    failed = []
    for name in names:
        try:
            makecal(caltype, name, **options)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        raise RuntimeError(f"makecal {caltype} failed for: " + ", ".join(failed))
    return names


# ========================================================================
# 7) The builders
#   One function per calibration type.  Each gets the product name and the
#   context, gathers that product's inputs (its master-file row, and the
#   dark, flat, PSF, ... valid on its MJD) and calls its build_* function.
#   They assume their prerequisites exist (see dependencies.py), except
#   modelpsf, multiwave and lsf, which make missing inputs themselves as
#   makecal.pro does.
#
#   Master calibrations: detector, dark, flat, bpm, fiber, sparse,
#   littrow, persist, persistmodel, response, modelpsf, multiwave, lsf.
#   Daily calibrations: psf, fpi, flux, wave, dailywave, dailylsf,
#   telluric.
# ========================================================================

@calibration_builder("detector")
def detector(name: str, context: CalibrationContext) -> None:
    """Build detector calibration ``name`` (apDetector) from its calibration-
    list row.
    """
    from .cal.detector import build_detector
    row = context.row("det", name)
    build_detector(
        name, linid=row["linid"], apred=context.apred,
        telescope=context.telescope, clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
    )


@calibration_builder("dark")
def dark(name: str, context: CalibrationContext) -> None:
    """Build dark calibration ``name`` (apDark) from its listed frames.

    With ``darkpersist=True`` (off by default), chips with a trap-model
    apPersistModel at the dark's MJD (the ``persistmodel`` of the
    calibration index) get each frame's persistence removed before the
    frames are combined; that needs makehist on the dark's nights first.
    It is off because the trap models predicted charge in the slowest
    family that the darks do not show (apDark-b-39860002 test,
    docs/design/persistence.md item 15): with them it made the dark worse.
    """
    from .cal.dark import build_dark
    frames = context.frames("dark", name)
    persistmodelid = None
    if context.option("darkpersist", False):
        persistmodelid = context.calid(
            context.calibrations(context.mjd(frames[0])),
            "persistmodelid", "persistmodel")
    build_dark(
        frames, apred=context.apred,
        telescope=context.telescope, clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
        persistmodelid=persistmodelid,
    )


@calibration_builder("flat")
def flat(name: str, context: CalibrationContext) -> None:
    """Build flat calibration ``name`` (apFlat) with the dark valid at its MJD.

    A row with ``nrep`` 0 is a stacked master flat: the normalized median
    of its frames (e.g. months of nightly internal flats), see
    :func:`~.flat.stack_flat_frames`.
    """
    from .cal.flat import build_flat
    row = context.row("flat", name)
    frames = context.frames("flat", name)
    # The calibrations valid on the night of the first flat frame
    calibrations = context.calibrations(context.mjd(frames[0]))
    stacked = int(row["nrep"]) == 0
    build_flat(
        frames, apred=context.apred, telescope=context.telescope,
        darkid=calibrations.get("darkid"), nrep=1 if stacked else row["nrep"],
        dithered=bool(row["dithered"]), clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
        combine="median" if stacked else "sum",
    )


@calibration_builder("bpm")
def bpm(name: str, context: CalibrationContext) -> None:
    """Build bad-pixel mask ``name`` (apBPM) from the dark and flat in its row.
    """
    from .cal.bpm import build_bpm
    row = context.row("bpm", name)
    build_bpm(
        name, apred=context.apred, telescope=context.telescope,
        darkid=row["darkid"], flatid=row["flatid"],
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )


@calibration_builder("fiber")
def fiber(name: str, context: CalibrationContext) -> None:
    """Build the fiber trace calibration (apETrace/fiber) of exposure ``name``,
    with the optional y shift from its row.
    """
    from .cal.psfcal import build_fiber
    calibrations = context.calibrations(context.mjd(name))
    row = context.row("fiber", name, required=False)
    # The row's optional y shift of the traces: one number, or one per
    #  chip as "[a,b,c]" (no row, an empty or a "#" column: no shift)
    yshift = None
    text = (str(row["yshift"]).strip()
            if row is not None and "yshift" in row.dtype.names else "")
    if text and not text.startswith("#"):
        yshift = [float(v) for v in text.strip("[] ").split(",")]
        yshift = yshift[0] if len(yshift) == 1 else yshift
    build_fiber(
        name, darkid=calibrations.get("darkid"), yshift=yshift,
        flatid=calibrations.get("flatid"), bpmid=calibrations.get("bpmid"),
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )


@calibration_builder("sparse")
def sparse(name: str, context: CalibrationContext) -> None:
    """Build sparse-pack calibration ``name`` for the model PSF from its frames
    and read limits.
    """
    from .cal.psfcal import build_sparse
    row = context.row("sparse", name)
    frames = context.frames("sparse", name)
    calibrations = context.calibrations(context.mjd(frames[0]))
    # The last read to use for each chip, e.g. "30,30,20"
    maxread = getnums(str(row["maxread"]))
    if len(maxread) != 3:
        raise ValueError(f"sparse:{name} maxread must contain three values")
    build_sparse(
        frames, darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"),
        bpmid=calibrations.get("bpmid"),
        fiberid=calibrations.get("fiberid"),
        darkframes=getnums(str(row["darkframes"])), dmax=row["dmax"],
        maxread=maxread, apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, threshold=0.2, unlock=context.unlock,
        verbose=context.verbose,
    )


@calibration_builder("littrow")
def littrow(name: str, context: CalibrationContext) -> None:
    """Build the Littrow ghost mask of exposure ``name`` with the calibrations
    valid at its MJD.
    """
    from .cal.littrow import build_littrow
    # The Littrow mask is measured on exposure "name"
    cmjd = context.load.cmjd(int(name))
    calibrations = context.calibrations(int(cmjd))
    build_littrow(
        name, darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"),
        bpmid=calibrations.get("bpmid"),
        sparseid=calibrations.get("sparseid"),
        fiberid=calibrations.get("fiberid"), apred=context.apred,
        telescope=context.telescope, clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
    )


@calibration_builder("psf")
def psf(name: str, context: CalibrationContext) -> None:
    """Build the traces and PSF of dome flat ``name``.

    Writes apPSF, apEPSF and apETrace per chip, or one merged apPSF per chip
    when ``APOGEE_PSF_MERGED`` is set (see :mod:`~apogee_drp.apred.psffile`).
    """
    from .cal.psfcal import build_psf
    calibrations = context.calibrations(context.mjd(name))
    build_psf(
        name, bpmid=calibrations.get("bpmid"),
        darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"),
        sparseid=calibrations.get("sparseid"),
        fiberid=calibrations.get("fiberid"),
        littrowid=calibrations.get("littrowid"),
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )

    
@calibration_builder("modelpsf")
def modelpsf(name: str, context: CalibrationContext) -> None:
    """Build model PSF ``name``, first making its sparse and PSF calibrations
    if needed (as makecal.pro).
    """
    from .cal.psfcal import build_modelpsf
    row = context.row("modelpsf", name)
    # As makecal.pro: make the sparse and PSF calibrations first if needed
    from dataclasses import replace
    deps = replace(context, clobber=False)
    if row["sparse"] and not context.load.product_exists("sparse", int(row["sparse"])):
        sparse(int(row["sparse"]), deps)
    if row["psf"] and not context.load.product_exists("psf", int(row["psf"])):
        psf(int(row["psf"]), deps)
    build_modelpsf(
        name, sparseid=row["sparse"], psfid=row["psf"],
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )


def _selected_psf(context: CalibrationContext, calibrations, number):
    """Choose the PSF to extract exposure ``number`` with: (psfid, modelpsf).

    The one rule for every builder that extracts (a wave or lsf row's own
    psfid is applied by its builder first):

    1. the ``psfid`` option;
    2. the model PSF: the ``modelpsf`` option, else the one valid on this
       MJD in the master file (``process`` traces with the night's PSF);
    3. no model PSF (the plate era): the night's PSF closest to
       ``number`` (:func:`~apogee_drp.apred.cal.utils.nearest_night_psf`).

    Raises RuntimeError if none of these gives a PSF.
    """
    if context.psfid is not None:
        return context.psfid, None
    model = context.modelpsf
    if model is None:
        model = context.calid(calibrations, "modelpsf", "modelpsfid")
    if model is not None:
        return None, model
    from .cal.utils import nearest_night_psf
    psfid = nearest_night_psf(context.load, int(number))
    if psfid is None:
        raise RuntimeError(
            f"No PSF to extract exposure {int(number):08d} with: no model PSF "
            "is valid on its MJD and its night has no complete PSF")
    return psfid, None


@calibration_builder("fpi")
def fpi(name: str, context: CalibrationContext) -> None:
    """Build the FPI wavelength solution of exposure ``name`` (apWaveFPI)."""
    from .cal.fpi import build_fpi
    calibrations = context.calibrations(context.mjd(name))
    psfid, model = _selected_psf(context, calibrations, name)
    build_fpi(
        name, name=name, darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"), psfid=psfid,
        modelpsf=model, fiberid=calibrations.get("fiberid"),
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )


@calibration_builder("persist")
def persist(name: str, context: CalibrationContext) -> None:
    """Build persistence calibration ``name`` from the dark and flat in its
    row.
    """
    from .cal.persistence import build_persist
    row = context.row("persist", name)
    cmjd = context.load.cmjd(int(name))
    calibrations = context.calibrations(int(cmjd))
    # row["darkid"]/row["flatid"] are the dark and flat exposures the mask
    #  is measured from; darkid=/flatid= are the dark and flat
    #  calibrations used to reduce them
    build_persist(
        name, row["darkid"], row["flatid"], apred=context.apred,
        telescope=context.telescope, thresh=row["thresh"], cmjd=cmjd,
        darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"),
        sparseid=calibrations.get("sparseid"),
        fiberid=calibrations.get("fiberid"), clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
    )


@calibration_builder("persistmodel")
def persistmodel(name: str, context: CalibrationContext) -> None:
    """Check persistence model ``name`` (apPersistModel-<chip>-<name>).

    An apPersistModel is now a trap model (PMODEL = 'TRAP',
    :mod:`~.cal.persisttrap`): release times, trap populations and the trap
    amounts of every covered pixel, for the chips with persistence.  The
    pipeline uses it (the ``hist`` step runs it through each night to make
    the apTrapState files, and ap3d subtracts the predicted persistence read
    by read), but makecal cannot make it yet: the per-pixel fit is still
    done by the scripts in ``prototypes/persistence/`` (``persist_pixfit.py``,
    then ``persist_tomodel.py``, which writes the file through the
    datamodel).  See ``docs/design/persistence.md`` and
    ``docs/design/persistence-review.md``.  IDL had no builder either
    (makecal.pro calls a MKPERSISTMODEL that does not exist).

    So makecal only reports whether the files are there.  Old IDL-format
    files (no PMODEL card) are still accepted here; ap3d and the ``hist``
    step ignore them.
    """
    context.row("persistmodel", name)
    # Named by MJD, chips b and c only (ap3d.pro:
    # apogee_filename('PersistModel',mjd=persistmodelid,chip=['b','c']))
    files = [context.load.filename("PersistModel", mjd=int(name), chip=chip)
             for chip in ("b", "c")]
    if all(os.path.exists(f) for f in files):
        if context.verbose:
            print(f" persistmodel {name}: files present (fitted outside "
                  "makecal)")
        return
    raise RuntimeError(
        f"apPersistModel {name} does not exist and cannot be built by makecal: "
        "the trap model is fitted outside makecal (prototypes/persistence/"
        "persist_pixfit.py and persist_tomodel.py)")


@calibration_builder("flux")
def flux(name: str, context: CalibrationContext) -> None:
    """Build the flux (fiber throughput) calibration of dome flat ``name``
    (apFlux).
    """
    from .cal.fluxcal import build_flux
    calibrations = context.calibrations(context.mjd(name))
    psfid, model = _selected_psf(context, calibrations, name)
    build_flux(
        [int(name)], apred=context.apred, telescope=context.telescope,
        cmjd=context.load.cmjd(int(name)),
        darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"), psfid=psfid,
        modelpsf=model, littrowid=calibrations.get("littrowid"),
        waveid=calibrations.get("waveid"),
        persistid=calibrations.get("persistid"), clobber=context.clobber,
        unlock=context.unlock, verbose=context.verbose,
    )


@calibration_builder("response")
def response(name: str, context: CalibrationContext) -> None:
    """Build the absolute response calibration ``name`` for its blackbody
    temperature (apResponse).
    """
    from .cal.fluxcal import build_response
    row = context.row("response", name)
    calibrations = context.calibrations(context.mjd(name))
    build_response(
        int(name), waveid=calibrations.get("waveid"), temp=row["temp"],
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )


@calibration_builder("wave")
def wave(name: str, context: CalibrationContext) -> None:
    """Build arc wavelength calibration ``name`` (apWave) from its listed
    frames or the single exposure.
    """
    from .cal.wavecal import build_wave
    # A master-file wave row lists the arc frames and their PSF; without a
    #  row, "name" is a single arc exposure
    row = context.row("wave", name, required=False)
    if row is None:
        frames, output_name, row_psfid = [int(name)], str(name), None
    else:
        frames = getnums(str(row["frames"]))
        output_name, row_psfid = str(row["name"]), row["psfid"]
    calibrations = context.calibrations(context.mjd(frames[0]))
    # The row's PSF, if it gives one; otherwise the usual choice
    if row_psfid not in (None, 0, "0", ""):
        psfid, model = row_psfid, None
    else:
        psfid, model = _selected_psf(context, calibrations, frames[0])
    build_wave(
        frames, apred=context.apred, telescope=context.telescope,
        name=output_name, darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"), psfid=psfid,
        modelpsf=model, fiberid=calibrations.get("fiberid"),
        clobber=context.clobber, nofit=context.nofit,
        unlock=context.unlock, plot=context.doplot, verbose=context.verbose,
    )


@calibration_builder("multiwave")
def multiwave(name: str, context: CalibrationContext) -> None:
    """Build multi-night wavelength calibration ``name``.

    As mkmultiwave.pro: the arc lines of each exposure pair are measured
    first (MAKECAL,wave=...,/nofit); the combined fit skips exposures
    without an apLines file.  The arcs are processed and extracted in
    ``wave/work/`` for this (``build_wave(private=True)``), so an old
    night's exposures directory is not touched.
    """
    from .cal.wavecal import build_multiwave, build_wave
    frames = context.frames("multiwave", name)
    # As mkmultiwave.pro: measure the arc lines of each exposure pair first
    # (MAKECAL,wave=...,/nofit). The combined fit (wave.wavecal) skips any
    # exposure without an apLines file.
    if context.clobber or not context.load.product_exists("multiwave", name):
        from dataclasses import replace
        from pathlib import Path
        from .cal.wavecal import _lines_file
        deps = replace(context, clobber=False, psfid=None)
        # The frames are arc pairs (one per lamp): measure the lines of
        #  each pair that has no apLines files yet
        for index in range(0, len(frames), 2):
            pair = frames[index:index + 2]
            if all(Path(_lines_file(context.load, f)).is_file() for f in pair):
                continue
            calibrations = context.calibrations(context.mjd(pair[0]))
            try:
                psfid, model = _selected_psf(deps, calibrations, pair[0])
                if model and not context.load.product_exists("modelpsf", model):
                    modelpsf(model, deps)
                build_wave(
                    pair, name=pair[0], apred=context.apred,
                    telescope=context.telescope,
                    darkid=calibrations.get("darkid"),
                    flatid=calibrations.get("flatid"), psfid=psfid,
                    modelpsf=model, fiberid=calibrations.get("fiberid"),
                    nofit=True, unlock=context.unlock, verbose=context.verbose,
                    private=True)
            except Exception as exc:
                print(f"multiwave {name}: line measurement failed for {pair}: {exc}")
    build_multiwave(
        frames, name=name,
        apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        dependencies=False, verbose=context.verbose,
        nproc=int(context.option("nproc", 1)),
    )


@calibration_builder("dailywave")
def dailywave(name: str, context: CalibrationContext) -> None:
    """Build the daily wavelength solution of MJD ``name``
    (apWave-<chip>-<mjd>).
    """
    from .cal.wavecal import build_dailywave
    # It reads the night's arcs as the nightly run extracted them (with the
    #  model PSF), so it needs no calibration IDs of its own
    mjd = int(name)
    build_dailywave(
        mjd, clobber=context.clobber, nofit=context.nofit,
        unlock=context.unlock, dependencies=context.dependencies, apred=context.apred,
        telescope=context.telescope, verbose=context.verbose,
        nproc=int(context.option("nproc", 1)),
    )

    
@calibration_builder("dailylsf")
def dailylsf(name: str, context: CalibrationContext) -> None:
    """Build the DailyLSF of MJD ``name`` (apLSF-<chip>-<mjd>): the night's
    reference LSF with each fiber's width updated from the FPI (or arcs) of
    the 7 nearest nights, as DailyWave.  See :mod:`.dailylsf`.
    """
    from .cal.dailylsf import build_dailylsf

    # The reference LSF valid on this night, from the master file
    mjd = int(name)
    refid = context.calibrations(mjd).get("lsf")
    if refid in (None, 0, "0", ""):
        raise ValueError(f"No reference LSF in the calibration list for MJD {mjd}")

    # The reference LSF of another night (DailyLSF uses the neighbouring
    #  nights that share this night's reference)
    def reference_of(night):
        value = context.calibrations(int(night)).get("lsf")
        return int(value) if str(value).strip().isdigit() else None

    build_dailylsf(
        mjd, int(refid), load=context.load, reference_of=reference_of,
        nproc=int(context.option("nproc", os.environ.get("SLURM_CPUS_ON_NODE", 1))),
        clobber=context.clobber, verbose=context.verbose,
    )


@calibration_builder("telluric")
def telluric(name: str, context: CalibrationContext) -> None:
    """Build the convolved telluric model calibration ``name`` (apTelluric)."""
    from .cal.telluric import build_telluric
    build_telluric(
        name, apred=context.apred, telescope=context.telescope,
        clobber=context.clobber, unlock=context.unlock,
        verbose=context.verbose,
    )

    
def _lsf_fpiid(row, lsffpi=None) -> int:
    """FPI exposure for the joint airglow+FPI LSF fit of an lsf row.

    The optional ``fpiid`` column is used only when DailyLSF is switched on
    (:func:`apogee_drp.dailylsf_enabled`). When it is off (the default) this
    returns 0, so LSF references are built from airglow lines only, as
    before the joint fit existed. ``lsffpi`` overrides the switch, so a
    joint-fit reference is built only when it is asked for.

    Parameters
    ----------
    row : numpy.void or mapping
        The lsf row from the calibration list.
    lsffpi : bool, optional
        True: use the row's FPI exposure; False: do not.  Default None:
        follow the DailyLSF switch.

    Returns
    -------
    int
        The FPI exposure number, or 0 for an airglow-only fit.

    Raises
    ------
    ValueError
        If ``lsffpi`` is True and the row has no FPI exposure.
    """
    from .. import dailylsf_enabled
    if not (dailylsf_enabled() if lsffpi is None else lsffpi):
        return 0
    names = row.dtype.names if hasattr(row, "dtype") else tuple(row.keys())
    fpiid = int(row["fpiid"]) if "fpiid" in names else 0
    if lsffpi and fpiid <= 0:
        raise ValueError(f"lsffpi: the lsf row {row['name']} has no FPI exposure (fpiid)")
    return fpiid


@calibration_builder("lsf")
def lsf(name: str, context: CalibrationContext) -> None:
    """Build LSF calibration ``name`` (apLSF), first making the multiwave and
    PSF calibrations it needs (as makecal.pro/mklsf.pro).
    """
    from .cal.lsf import build_lsf
    row = context.row("lsf", name)
    frames = context.frames("lsf", name)
    calibrations = context.calibrations(context.mjd(frames[0]))
    # As in makecal.pro/mklsf.pro: make the multiwave and PSF calibrations
    # this LSF needs if they do not exist yet (without clobbering them).
    from dataclasses import replace
    deps = replace(context, clobber=False)
    waveid = context.calid(calibrations, "multiwaveid", "waveid")
    if waveid and not context.load.product_exists("multiwave", waveid):
        multiwave(waveid, deps)
    if row["psfid"] and not context.load.product_exists("psf", int(row["psfid"])):
        psf(int(row["psfid"]), deps)
    # The FPI exposure for a joint airglow+FPI fit (0 unless DailyLSF is on
    # or lsffpi asks for it)
    fpiid = _lsf_fpiid(row, context.option("lsffpi"))
    wing = context.option("wing", "free")
    wing_arcs = context.frames("multiwave", waveid) if wing == "measure" else None
    build_lsf(
        frames, context.calid(calibrations, "multiwaveid", "waveid"),
        fpiid=fpiid if fpiid > 0 else None,
        native_nproc=int(context.option("nproc", os.environ.get("SLURM_CPUS_ON_NODE", 1))),
        darkid=calibrations.get("darkid"),
        flatid=calibrations.get("flatid"), psfid=row["psfid"],
        fiberid=calibrations.get("fiberid"), full=context.full,
        newwave=context.newwave, clobber=context.clobber,
        plot=context.doplot, unlock=context.unlock, apred=context.apred,
        telescope=context.telescope, verbose=context.verbose,
        wing=wing, wing_arcs=wing_arcs,
    )
