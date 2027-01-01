"""Work out which calibrations each calibration product needs, without building anything.

Most calibration products need others: a flat needs a dark, a PSF needs a
dark, flat, sparse, fiber and Littrow, an LSF needs a multiwave and a PSF,
and so on.  IDL makecal found these by calling itself recursively while
building, so inside one Slurm job, one at a time.  This module computes
the whole graph up front instead.  It is used by

* ``mkmastercals`` (:func:`calibration_dependency_tree`), to see which
  master calibrations a range of MJDs needs and which are missing, before
  it submits the makecal jobs;
* :func:`apogee_drp.apred.makecal.makecal` with ``dependencies=True``, to
  build a product's missing prerequisites first.

The pieces
----------
:class:`CalibrationNode`
    One product: its type and name, e.g. ``CalibrationNode("dark",
    "53540002")``.
:class:`CalibrationDependencyResolver`
    Knows the rules.  :meth:`~CalibrationDependencyResolver.direct_dependencies`
    gives a product's direct prerequisites, read from its row of the
    master calibration file and the calibrations valid on its MJD;
    :meth:`~CalibrationDependencyResolver.resolve` follows them
    recursively.  A product that already exists is a leaf: its own
    prerequisites are not followed, so old calibrations are never rebuilt
    because a new product refers to them.
:class:`CalibrationGraph`
    The result: the products, which exist, and the edges.
    :meth:`~CalibrationGraph.topological_levels` orders them so that each
    level needs only products of earlier levels (the build order), and
    :meth:`~CalibrationGraph.format_tree` prints them.

The rules (direct prerequisites; "valid" = the one valid on the product's MJD)
-----------------------------------------------------------------------------
Each rule lists exactly the calibrations the product's builder uses
(tests/calibration/test_dependency_rules_match_builders.py checks this).
"Reduction" means the valid dark, flat and BPM: builders that reduce
exposures with ``process()`` need all three, as ``process`` reads
apBPM-<darkid>.  "Its PSF" is the extraction PSF, as makecal's
``_selected_psf`` chooses it: the ``psfid`` option, else the ``modelpsf``
option or the valid model PSF.  On nights with no model PSF (the plate
era) the builder uses the night's nearest existing PSF, which needs no
building, so the rule then lists none.

=============  ==============================================================
detector       none
dark           none (made from the raw ramps alone)
flat           the valid dark
bpm            the dark and flat in its row
fiber          the valid dark, flat and BPM
sparse         the valid dark, flat, BPM and fiber
littrow        the valid dark, flat, BPM, sparse and fiber
psf            as littrow, plus the valid littrow
modelpsf       the sparse and psf in its row
wave           reduction, and the row's psfid (else its PSF)
multiwave      for each arc pair in its row: reduction and the valid model
               PSF on the pair's night (the builder measures the lines
               itself, so no wave solutions are needed)
lsf            reduction, the valid multiwave and the psf in its row
persist        reduction
persistmodel   none (only checked: the trap model is fitted outside makecal)
dailywave      the valid BPM, fiber and model PSF (for the night's arcs)
fpi            reduction, the night's dailywave, and its PSF
flux           reduction, the valid littrow, persist and wave, and its PSF
response       the flux calibration of the same exposure, the valid wave
telluric       its wave (or dailywave) and lsf (or dailylsf)
dailylsf       the valid lsf and the night's dailywave
=============  ==============================================================

Example
-------
>>> from apogee_drp.apred.cal.dependencies import calibration_dependency_tree
>>> graph = calibration_dependency_tree(61390, 61398, apred="daily",   # doctest: +SKIP
...                                     telescope="apo25m")
>>> graph.required_by_type()          # the missing products, by type   # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .index import getnums

__all__ = [
    "CalibrationNode",
    "CalibrationGraph",
    "CalibrationDependencyResolver",
    "apload_exists",
    "calibration_dependency_tree",
]


DEFAULT_MASTER_CALTYPES = (
    "detector",
    "dark",
    "flat",
    "bpm",
    "fiber",
    "sparse",
    "littrow",
    "response",
    "modelpsf",
    "multiwave",
    "lsf",
)


def _canonical_name(value) -> str:
    """Normalize numeric IDs while preserving compound names."""

    text = str(value).strip()
    try:
        return str(int(text))
    except ValueError:
        return text


def apload_exists(load, node: "CalibrationNode") -> bool:
    """Return True if all files of a calibration product are on disk.

    The default ``exists`` test for :class:`CalibrationDependencyResolver`.

    Parameters
    ----------
    load : ApLoad
        Loader for the reduction version and telescope.
    node : CalibrationNode
        The product to check.

    Returns
    -------
    exists : bool
        ``load.product_exists(node.caltype, node.name)``: True only if
        every file registered for the product in
        :mod:`apogee_drp.datamodel.products` exists.
    """

    return bool(load.product_exists(node.caltype, node.name))


def calibration_dependency_tree(
    mjdstart: int,
    mjdstop: int | None = None,
    *,
    apred: str | None = None,
    telescope: str | None = None,
    load=None,
    caltypes: Sequence[str] | None = None,
    calfile: str | None = None,
    check_exists: bool = True,
    print_tree: bool = True,
    logger=None,
) -> "CalibrationGraph":
    """List every calibration product needed for a range of MJDs.

    Nothing is built.  This is the planning step that ``mkmastercals``
    runs before submitting Slurm jobs, and it is useful on its own to see
    which calibrations a set of nights needs and which are missing.

    1. Reads the master calibration file and picks every master
       calibration of the types in ``caltypes`` whose ``mjd1``-``mjd2``
       range overlaps ``mjdstart``-``mjdstop``.  These are the roots.
    2. Adds the prerequisites of each root recursively, even if they fall
       outside the MJD range.  For example, a flat needs the dark valid at
       the flat's MJD, and a BPM needs the dark and flat in its row.  An
       LSF needs its multiwave and PSF, which need the dark, flat, sparse
       and fiber calibrations valid at their MJDs.
    3. If ``check_exists``, a product whose files are all on disk is
       marked as existing and its own prerequisites are not followed, so
       old calibrations are never rebuilt just because a new product
       refers to them.

    Parameters
    ----------
    mjdstart : int
        First MJD of the range.
    mjdstop : int, optional
        Last MJD of the range (inclusive).  Default ``mjdstart``, i.e. one
        night.
    apred : str, optional, keyword-only
        Reduction version, e.g. ``"daily"``.  Required unless ``load`` is
        given.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Required unless
        ``load`` is given.
    load : ApLoad, optional, keyword-only
        Existing :class:`~apogee_drp.utils.apload.ApLoad` instance, used
        instead of ``apred`` and ``telescope``.
    caltypes : sequence of str, optional, keyword-only
        Calibration types to use as roots.  Default
        ``DEFAULT_MASTER_CALTYPES``: detector, dark, flat, bpm, fiber,
        sparse, littrow, response, modelpsf, multiwave and lsf (the master
        calibrations made by ``mkmastercals``).  Prerequisites of other
        types are still included.
    calfile : str, optional, keyword-only
        Path of the master calibration file.  Default
        ``$APOGEE_DRP_DIR/data/cal/<instrument>.par``.
    check_exists : bool, optional, keyword-only
        Check the reduction directory for each product and mark the ones
        that exist (see step 3).  Set False to list everything regardless
        of what is on disk.  Default True.
    print_tree : bool, optional, keyword-only
        Print the dependency tree and a one-line summary.  Default True.
    logger : logging.Logger, optional, keyword-only
        Send the printed tree to this logger (at INFO) instead of stdout.

    Returns
    -------
    graph : CalibrationGraph
        ``graph.roots`` are the products picked in step 1,
        ``graph.dependencies`` maps each product to its direct
        prerequisites, ``graph.existing`` holds the products already on
        disk and ``graph.missing`` the ones to build.  Use
        ``graph.topological_levels(missing_only=True)`` to get groups of
        products that can be built in parallel, prerequisites first.

    Raises
    ------
    ValueError
        If ``mjdstop < mjdstart``, if neither ``load`` nor both ``apred``
        and ``telescope`` are given, or if the dependencies form a cycle.
    EnvironmentError
        If ``calfile`` is not given and ``APOGEE_DRP_DIR`` is not set.

    See Also
    --------
    apogee_drp.apred.makecal.makecal : Build a product, with
        ``dependencies=True`` to build its missing prerequisites.

    Examples
    --------
    >>> from apogee_drp.apred.cal.dependencies import calibration_dependency_tree
    >>> graph = calibration_dependency_tree(   # doctest: +SKIP
    ...     61370, 61377, apred="daily", telescope="apo25m")
    Calibration dependency tree:
    bpm:53540002 [exists]
    <BLANKLINE>
    dark:53540002 [exists]
    ...
    lsf:53780015 [missing]
    |   multiwave:53640000 [missing]
    |   |   wave:53640005 [exists]
    ...
    |       wave:53830005 [exists]
        psf:53780002 [exists]
    ...
    11 requested products; 26 including dependencies; 2 missing.
    >>> for level in graph.topological_levels(missing_only=True):   # doctest: +SKIP
    ...     print([str(node) for node in level])
    ['multiwave:53640000']
    ['lsf:53780015']

    (Output from the daily reduction on 2026-12-11.  Levels are in build
    order: the multiwave solution must be made before the LSF.)
    """

    if mjdstop is None:
        mjdstop = mjdstart
    mjdstart, mjdstop = int(mjdstart), int(mjdstop)
    if mjdstop < mjdstart:
        raise ValueError("mjdstop must be greater than or equal to mjdstart")

    if load is None:
        if apred is None or telescope is None:
            raise ValueError("Provide either load or both apred and telescope")
        from ...utils.apload import ApLoad

        load = ApLoad(apred=apred, telescope=telescope)

    if calfile is None:
        drp_dir = os.environ.get("APOGEE_DRP_DIR")
        if not drp_dir:
            raise EnvironmentError(
                "APOGEE_DRP_DIR must be set when calfile is not supplied"
            )
        calfile = os.path.join(drp_dir, "data", "cal", load.instrument + ".par")

    from .index import readcal

    caldict = readcal(calfile)
    exists = (lambda node: apload_exists(load, node)) if check_exists else None
    resolver = CalibrationDependencyResolver(caldict, load, exists=exists)
    requested_types = DEFAULT_MASTER_CALTYPES if caltypes is None else caltypes
    mjds = np.arange(mjdstart, mjdstop + 1, dtype=int)
    roots = resolver.roots_for_mjds(mjds, requested_types)
    graph = resolver.resolve(roots)
    if print_tree:
        tree = graph.format_tree(show_existing=check_exists)
        summary = (
            f'{len(graph.roots)} requested products; '
            f'{len(graph.nodes)} including dependencies; '
            f'{len(graph.missing)} missing.'
        )

        if logger is not None:
            logger.info('Calibration dependency tree:')
            for line in tree.splitlines():
                logger.info(line)
            logger.info(summary)
        else:
            print('Calibration dependency tree:')
            print(tree)
            print()
            print(summary)

    return graph


@dataclass(frozen=True, order=True)
class CalibrationNode:
    """One calibration product, identified by type and name.

    Parameters
    ----------
    caltype : str
        Calibration type in lower case, as used by ``makecal`` (e.g.
        ``"dark"``, ``"detector"``, ``"dailywave"``).
    name : str
        Calibration name or ID.  Numeric IDs are stored without leading
        zeros (``"2410013"``, not ``"02410013"``), so the same product
        always gives the same node.  Use
        :meth:`CalibrationDependencyResolver.node` to build one with this
        normalization.

    Nodes are frozen (hashable) and sort by (caltype, name).
    ``str(node)`` gives ``"caltype:name"``.
    """

    caltype: str
    name: str

    def __str__(self) -> str:
        """``caltype:name``, as used in logs and the dependency tree."""
        return f"{self.caltype}:{self.name}"


@dataclass
class CalibrationGraph:
    """Calibration products and their prerequisites.

    Returned by :meth:`CalibrationDependencyResolver.resolve` and
    :func:`calibration_dependency_tree`, and by
    ``makecal(..., return_graph=True)``.

    Attributes
    ----------
    roots : set of CalibrationNode
        The products that were asked for.
    dependencies : dict of CalibrationNode to set of CalibrationNode
        Direct prerequisites of every product in the graph.  Products that
        already exist have an empty set, because their prerequisites are
        not followed.
    existing : set of CalibrationNode
        Products whose files were all found on disk.
    nodes : set of CalibrationNode
        Every product in the graph (read-only property).
    missing : set of CalibrationNode
        ``nodes - existing``: the products that still need building
        (read-only property).
    """

    roots: set[CalibrationNode] = field(default_factory=set)
    dependencies: dict[CalibrationNode, set[CalibrationNode]] = field(
        default_factory=dict
    )
    existing: set[CalibrationNode] = field(default_factory=set)

    @property
    def nodes(self) -> set[CalibrationNode]:
        """Every node of the graph, as dependent or dependency."""
        result = set(self.dependencies)
        for values in self.dependencies.values():
            result.update(values)
        return result

    @property
    def missing(self) -> set[CalibrationNode]:
        """Nodes whose products do not exist yet."""
        return self.nodes - self.existing

    def required_by_type(self, missing_only: bool = True) -> dict[str, list[str]]:
        """Return calibration names grouped for ``mkmastercals`` stages."""

        selected = self.missing if missing_only else self.nodes
        result: dict[str, list[str]] = {}
        for node in sorted(selected):
            result.setdefault(node.caltype, []).append(node.name)
        return result

    def required_names(self, caltype: str, missing_only: bool = True) -> set[str]:
        """Return names needed in one calibration stage."""

        selected = self.missing if missing_only else self.nodes
        return {
            node.name for node in selected
            if node.caltype == caltype.lower()
        }

    def is_required(
        self, caltype: str, name, missing_only: bool = True
    ) -> bool:
        """Return whether one product should be run by ``mkmastercals``."""

        return _canonical_name(name) in self.required_names(
            caltype, missing_only=missing_only
        )

    def topological_levels(self, missing_only: bool = False) -> list[list[CalibrationNode]]:
        """Group the products into levels that can be built in parallel.

        Every product in a level depends only on products in earlier
        levels (or on products left out by ``missing_only``), so the levels
        can be run in order, with the products of one level run at the
        same time.

        Parameters
        ----------
        missing_only : bool, optional
            Include only the products that do not exist yet.  Default
            False (all products).

        Returns
        -------
        levels : list of list of CalibrationNode
            The levels in build order.  Each level is sorted.

        Raises
        ------
        ValueError
            If the dependencies contain a cycle.
        """

        selected = self.missing if missing_only else self.nodes
        remaining = set(selected)
        levels: list[list[CalibrationNode]] = []
        while remaining:
            ready = sorted(
                node for node in remaining
                if not ((self.dependencies.get(node, set()) & selected) & remaining)
            )
            if not ready:
                cycle = ", ".join(str(node) for node in sorted(remaining))
                raise ValueError(f"Calibration dependency cycle detected among: {cycle}")
            levels.append(ready)
            remaining.difference_update(ready)
        return levels

    def format_tree(self, show_existing: bool = True) -> str:
        """Return the graph as an indented text tree, one product per line.

        Each root is followed by its prerequisites, indented, recursively.
        A product needed by several others appears under each of them.

        Parameters
        ----------
        show_existing : bool, optional
            Add ``[exists]`` or ``[missing]`` after each product.  Default
            True.

        Returns
        -------
        tree : str
            The tree, with roots separated by blank lines.  A dependency
            loop is marked ``[cycle]``.
        """

        lines: list[str] = []

        def visit(node: CalibrationNode, prefix: str, path: set[CalibrationNode]) -> None:
            """Append ``node`` and, recursively, its dependencies to the tree
            lines.
            """
            state = " [exists]" if node in self.existing else " [missing]"
            lines.append(prefix + str(node) + (state if show_existing else ""))
            if node in path:
                lines[-1] += " [cycle]"
                return
            children = sorted(self.dependencies.get(node, set()))
            for index, child in enumerate(children):
                last = index == len(children) - 1
                visit(child, prefix + ("    " if last else "|   "), path | {node})

        for index, root in enumerate(sorted(self.roots)):
            if index:
                lines.append("")
            visit(root, "", set())
        return "\n".join(lines)


class CalibrationDependencyResolver:
    """Work out which calibrations each calibration product needs.

    The rules here mirror what each builder in
    :mod:`apogee_drp.apred.makecal` looks up, so that the whole graph
    can be known before anything is built.  For each product, the
    prerequisites are either named in its master calibration row (e.g. a
    BPM's ``darkid`` and ``flatid``) or are the calibrations valid at the
    product's MJD (e.g. the dark used by a flat).

    Parameters
    ----------
    caldict : dict of str to numpy structured array or None
        Master calibration tables, as returned by
        :func:`apogee_drp.apred.cal.index.readcal`.
    load : ApLoad
        :class:`~apogee_drp.utils.apload.ApLoad` instance.  Its ``cmjd``
        method gives the MJD of an exposure number.
    exists : callable, optional
        ``exists(node) -> bool``.  Should return True only when all files
        of the product are on disk.  Existing products become leaves of
        the graph.  Default None: treat everything as missing.
    options : dict, optional
        ``makecal`` options that change which PSF a product uses
        (``psfid``, ``modelpsf``) and so change its
        prerequisites.  Default None.
    """

    def __init__(
        self,
        caldict: Mapping[str, np.ndarray | None],
        load,
        exists: Callable[[CalibrationNode], bool] | None = None,
        options: Mapping[str, object] | None = None,
    ) -> None:
        """Set up a resolver for a calibration list.

        ``caldict`` holds the calibration tables by type (as read from the
        calibration list file), ``load`` is an ApLoad, ``exists`` optionally
        overrides the product-existence test, and ``options`` holds makecal
        options that change dependencies (PSF choice, ``nofit`` ...).
        """
        self.caldict = caldict
        self.load = load
        self.exists = exists
        self.options = {} if options is None else dict(options)

    @staticmethod
    def node(caltype: str, name) -> CalibrationNode | None:
        """Make the graph node of one calibration product.

        Parameters
        ----------
        caltype : str
            Calibration type, any case.  ``"det"`` (the name in the master
            calibration file) becomes ``"detector"``.
        name : int or str
            Calibration name or ID.  Numeric names lose leading zeros.

        Returns
        -------
        node : CalibrationNode or None
            None if ``name`` is None, empty, ``"0"`` or ``"None"`` (the
            calibration file's way of saying "no calibration").
        """
        if name is None:
            return None
        text = _canonical_name(name)
        if text in ("", "0", "None"):
            return None
        kind = caltype.lower()
        if kind == "det":
            kind = "detector"
        return CalibrationNode(kind, text)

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

    def _row(self, caltype: str, name, required: bool = True):
        """The last calibration-list row of ``caltype`` named ``name`` (None or
        KeyError if absent).
        """
        table = self.caldict.get(caltype)
        if table is not None and "name" in table.dtype.names:
            matches = [row for row in table if self._same_name(row["name"], name)]
            if matches:
                return matches[-1]
        if required:
            raise KeyError(f"No {caltype!r} calibration entry named {name!r}")
        return None

    def _valid(self, caltype: str, mjd: int) -> CalibrationNode | None:
        """Node of the ``caltype`` calibration valid at ``mjd`` (the last row
        whose mjd1..mjd2 covers it).
        """
        table = self.caldict.get(caltype)
        if table is None:
            return None
        matches = table[(mjd >= table["mjd1"]) & (mjd <= table["mjd2"])]
        if len(matches) == 0:
            return None
        return self.node(caltype, matches[-1]["name"])

    def _mjd(self, exposure) -> int:
        """Calibration MJD of an exposure number."""
        return int(self.load.cmjd(int(exposure)))

    def _row_mjd(self, caltype: str, name, frame_field: str | None = None) -> int:
        """MJD of a calibration: of its name, or of the first frame listed in
        ``frame_field``.
        """
        if frame_field is None:
            return self._mjd(name)
        row = self._row(caltype, name)
        frames = getnums(str(row[frame_field]))
        if not frames:
            raise ValueError(f"{caltype}:{name} has no frames in {frame_field}")
        return self._mjd(frames[0])

    @staticmethod
    def _clean(nodes: Iterable[CalibrationNode | None]) -> set[CalibrationNode]:
        """The non-None nodes as a set."""
        return {node for node in nodes if node is not None}

    def _extraction_psf(self, mjd: int, *, use_psfid: bool = True):
        """The PSF a builder extracts with, as makecal's ``_selected_psf``:
        the ``psfid`` option, else the ``modelpsf`` option or the model
        PSF valid at ``mjd`` (none in the plate era: the builder then uses
        an existing PSF of the night).
        """
        psfid = self.options.get("psfid", self.options.get("psf"))
        if use_psfid and psfid is not None:
            return self.node("psf", psfid)
        modelpsf = self.options.get("modelpsf")
        return (self.node("modelpsf", modelpsf) if modelpsf is not None
                else self._valid("modelpsf", mjd))

    def _reduction(self, mjd: int) -> list:
        """What ``process()`` reduces exposures with: the dark and flat
        valid at ``mjd``, and the BPM (``process`` reads apBPM-<darkid>).
        """
        return [self._valid("dark", mjd), self._valid("flat", mjd),
                self._valid("bpm", mjd)]

    def direct_dependencies(self, node: CalibrationNode) -> set[CalibrationNode]:
        """Return the calibrations one product needs directly (not recursively).

        The rules follow the ``makecal`` builders.  For example: a dark
        needs the detector calibration valid at its MJD; a flat needs the
        dark; a BPM needs the dark and flat in its row; a PSF needs the
        dark, flat, sparse, fiber and littrow valid at its MJD; an
        LSF needs its multiwave and PSF.  The detector has no
        prerequisites.

        Parameters
        ----------
        node : CalibrationNode
            The product.

        Returns
        -------
        dependencies : set of CalibrationNode
            Its direct prerequisites.  Calibrations named 0 or blank in
            the calibration file are left out.

        Raises
        ------
        KeyError
            If the product's row is not in the calibration file.
        ValueError
            If the row has no frames, or the type has no rule.
        """

        # One rule per calibration type (see the table in the module
        #  docstring).  _valid(type, mjd) is the calibration of that type
        #  valid on mjd; node(type, name) one named in the product's row.
        kind, name = node.caltype, node.name
        if kind == "detector":
            return set()
        if kind == "dark":
            # build_dark uses no other calibration (only the raw ramps)
            return set()
        if kind == "flat":
            mjd = self._row_mjd("flat", name, "frames")
            return self._clean([self._valid("dark", mjd)])
        if kind == "bpm":
            row = self._row("bpm", name)
            return self._clean([
                self.node("dark", row["darkid"]),
                self.node("flat", row["flatid"]),
            ])
        if kind == "fiber":
            # Fiber is now an ETrace-only product; sparse is deliberately not
            # a dependency, which avoids the historical fiber/sparse cycle.
            mjd = self._row_mjd("fiber", name)
            return self._clean([
                self._valid("dark", mjd), self._valid("flat", mjd),
                self._valid("bpm", mjd),
            ])
        if kind == "sparse":
            mjd = self._row_mjd("sparse", name, "frames")
            return self._clean([
                self._valid("dark", mjd), self._valid("flat", mjd),
                self._valid("bpm", mjd), self._valid("fiber", mjd),
            ])
        if kind in ("littrow", "psf"):
            mjd = self._row_mjd("littrow", name) if kind == "littrow" else self._mjd(name)
            dependencies = [
                self._valid("dark", mjd), self._valid("flat", mjd),
                self._valid("bpm", mjd), self._valid("sparse", mjd),
                self._valid("fiber", mjd),
            ]
            if kind == "psf":
                dependencies.append(self._valid("littrow", mjd))
            return self._clean(dependencies)
        if kind == "modelpsf":
            row = self._row("modelpsf", name)
            return self._clean([
                self.node("sparse", row["sparse"]),
                self.node("psf", row["psf"]),
            ])
        if kind == "wave":
            # The arcs are reduced with process(), and extracted with the
            #  row's PSF, or else the usual PSF choice
            row = self._row("wave", name, required=False)
            if row is None:
                mjd = self._mjd(name)
                psf = self._extraction_psf(mjd)
            else:
                frames = getnums(str(row["frames"]))
                mjd = self._mjd(frames[0])
                psf = (self.node("psf", row["psfid"])
                       if row["psfid"] not in (None, 0, "0", "")
                       else self._extraction_psf(mjd))
            return self._clean(self._reduction(mjd) + [psf])
        if kind == "multiwave":
            # The builder measures the lines of each arc pair itself
            #  (build_wave with nofit, extracted with the model PSF valid on
            #  the pair's night, which it makes if missing), so a multiwave
            #  needs what those reductions need, not full wave solutions.
            row = self._row("multiwave", name)
            frames = getnums(str(row["frames"])) or []
            dependencies = []
            for frame in frames[::2]:
                mjd = self._mjd(frame)
                dependencies += self._reduction(mjd)
                dependencies.append(self._extraction_psf(mjd, use_psfid=False))
            return self._clean(dependencies)
        if kind == "lsf":
            row = self._row("lsf", name)
            frames = getnums(str(row["frames"]))
            mjd = self._mjd(frames[0])
            return self._clean(self._reduction(mjd) + [
                self._valid("multiwave", mjd),
                self.node("psf", row["psfid"]),
            ])
        if kind == "persist":
            mjd = self._row_mjd("persist", name)
            return self._clean(self._reduction(mjd))
        if kind == "persistmodel":
            return set()
        if kind == "dailywave":
            mjd = int(name)
            dependencies = [
                self._valid("bpm", mjd), self._valid("fiber", mjd),
            ]
            modelpsf = self.options.get("modelpsf")
            dependencies.append(
                self.node("modelpsf", modelpsf)
                if modelpsf is not None else self._valid("modelpsf", mjd)
            )
            return self._clean(dependencies)
        if kind == "fpi":
            # The night's FPI exposures are reduced with process(); the
            #  solution starts from the night's DailyWave
            mjd = self._mjd(name)
            return self._clean(self._reduction(mjd) + [
                self.node("dailywave", mjd), self._extraction_psf(mjd),
            ])
        if kind == "flux":
            # Reduced with process(), with the Littrow and persistence masks;
            #  the wave solution is used for blackbody references
            mjd = self._mjd(name)
            return self._clean(self._reduction(mjd) + [
                self._valid("littrow", mjd), self._valid("persist", mjd),
                self._valid("wave", mjd), self._extraction_psf(mjd),
            ])
        if kind == "response":
            # build_response uses the flux calibration of the same
            #  exposure and the wave solution valid on its night
            self._row("response", name)
            mjd = self._mjd(name)
            return self._clean([
                self.node("flux", name), self._valid("wave", mjd),
            ])
        if kind == "telluric":
            parts = name.split("-")
            if len(parts) != 2:
                raise ValueError(
                    f"Telluric name must be '<waveid>-<lsfid>', got {name!r}"
                )
            waveid, lsfid = parts
            wavekind = "dailywave" if int(waveid) < 10_000_000 else "wave"
            lsfkind = "dailylsf" if int(lsfid) < 10_000_000 else "lsf"
            return self._clean([
                self.node(wavekind, waveid), self.node(lsfkind, lsfid),
            ])
        if kind == "dailylsf":
            mjd = int(name)
            return self._clean([
                self._valid("lsf", mjd), self.node("dailywave", mjd),
            ])
        raise ValueError(f"No dependency rule is defined for calibration type {kind!r}")

    def roots_for_mjds(
        self, mjds: Sequence[int], caltypes: Sequence[str]
    ) -> set[CalibrationNode]:
        """Pick the master calibrations valid on any of the given MJDs.

        Parameters
        ----------
        mjds : sequence of int
            MJDs to cover.
        caltypes : sequence of str
            Calibration types to look in, e.g. ``["dark", "flat"]``.
            Types without a table in the calibration file are skipped.

        Returns
        -------
        roots : set of CalibrationNode
            Every row of those types whose ``mjd1``-``mjd2`` range contains
            at least one of ``mjds``.  Rows named ``0`` or blank are left
            out.
        """

        values = np.asarray(mjds, dtype=int)
        roots: set[CalibrationNode] = set()
        aliases = {"detector": "det", "modelpsf": "modelpsf"}
        for requested_type in caltypes:
            kind = requested_type.lower()
            table_type = aliases.get(kind, kind)
            table = self.caldict.get(table_type)
            if table is None:
                continue
            for row in table:
                if np.any((values >= row["mjd1"]) & (values <= row["mjd2"])):
                    root = self.node(kind, row["name"])
                    if root is not None:
                        roots.add(root)
        return roots

    def resolve(
        self, roots: Iterable[CalibrationNode | tuple[str, object]]
    ) -> CalibrationGraph:
        """Build the dependency graph of the given products.

        Follows :meth:`direct_dependencies` recursively, depth first.  A
        product for which ``exists`` returns True is recorded as existing
        and its prerequisites are not followed.

        Parameters
        ----------
        roots : iterable of CalibrationNode or (str, object) tuples
            The products to resolve, as nodes or ``(caltype, name)``
            pairs, e.g. ``[("lsf", 61000004)]``.  Names are normalized as
            in :meth:`node`, and empty or zero names are dropped.

        Returns
        -------
        graph : CalibrationGraph
            The roots, all their prerequisites, and which exist.

        Raises
        ------
        ValueError
            If the dependencies contain a cycle.
        KeyError
            If a product refers to a master calibration row that is not in
            the calibration file.
        """

        # The roots as nodes, with their names normalized
        normalized = set()
        for item in roots:
            if isinstance(item, CalibrationNode):
                normalized.add(CalibrationNode(item.caltype, _canonical_name(item.name)))
            else:
                node = self.node(str(item[0]), item[1])
                if node is not None:
                    normalized.add(node)
        graph = CalibrationGraph(roots=normalized)
        visiting: set[CalibrationNode] = set()

        def visit(node: CalibrationNode) -> None:
            """Depth-first resolution of one node; existing products are leaves
            and cycles raise.
            """
            if node in visiting:
                raise ValueError(f"Calibration dependency cycle reaches {node}")
            if node in graph.dependencies:
                return
            visiting.add(node)
            # An existing product is a satisfied leaf.  Its own prerequisites
            # are not execution requirements and must not trigger rebuilding
            # older calibrations outside the requested MJD range.
            if self.exists is not None and self.exists(node):
                graph.existing.add(node)
                graph.dependencies[node] = set()
                visiting.remove(node)
                return
            dependencies = self.direct_dependencies(node)
            graph.dependencies[node] = dependencies
            for dependency in dependencies:
                visit(dependency)
            visiting.remove(node)

        # Resolve every root, depth first
        for root in sorted(normalized):
            visit(root)
        return graph
