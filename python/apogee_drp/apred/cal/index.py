"""Master calibration-index parsing and nightly selection.

This is the public home for the former ``readcal``, ``readcalstr``, and
``getcal`` IDL routines.  The main parser remains in :mod:`apogee_drp.apred.mkcal`
for compatibility with existing DRP callers.
"""

from __future__ import annotations

import numpy as np


def readcal(*args, **kwargs):
    """Read a master calibration file into one table per calibration type.

    The master calibration file (e.g. ``$APOGEE_DRP_DIR/data/cal/
    apogee-n.par`` for APO, ``apogee-s.par`` for LCO) lists every master
    calibration and the MJD range it applies to, one per line, e.g.::

        dark   56861 99999 15640003 15640003-15640021
        flat   99999 99999 02410013 2410013-2410022 1 0
        bpm    55600 56860 12910009 12910009 4750009

    The first word is the calibration type, followed by the first and last
    MJD it is valid for (``mjd1``, ``mjd2``), its name/ID and type-specific
    columns.  Lines starting with ``#`` and blank lines are skipped.  This
    calls :func:`apogee_drp.apred.mkcal.readcal`.

    Parameters
    ----------
    calfile : str
        Path of the master calibration file.

    Returns
    -------
    caldict : OrderedDict of str to numpy structured array or None
        One entry per calibration type: ``sparsegrid``, ``dark``,
        ``flat``, ``sparse``, ``modelpsf``, ``fiber``, ``badfiber``,
        ``fixfiber``, ``q3fix``, ``wave``, ``multiwave``, ``lsf``,
        ``det``, ``bpm``, ``littrow``, ``persist``, ``persistmodel`` and
        ``response``.  Every table has ``mjd1``, ``mjd2`` and (except
        ``sparsegrid``) ``name`` fields, plus the type's own columns, e.g.
        ``frames`` (a frame list string for :func:`getnums`) for darks and
        flats, ``darkid``/``flatid`` for bpm and persist, ``psfid`` for
        wave, lsf and littrow, ``yshift`` for fiber.  A type with no lines
        in the file is None.

    Raises
    ------
    ValueError
        If the file does not exist or has no calibration lines.

    See Also
    --------
    getcal : Pick the calibrations valid for one MJD.

    Examples
    --------
    >>> import os
    >>> from apogee_drp.apred.cal import readcal
    >>> cal = readcal(os.path.expandvars("$APOGEE_DRP_DIR/data/cal/apogee-n.par"))
    >>> cal["dark"]["name"][-1], cal["dark"]["frames"][-1]
    ('53540002', '53540002-53540016,53550002-53550016')
    """
    from apogee_drp.apred.mkcal import readcal as implementation
    return implementation(*args, **kwargs)


def getcal(*args, **kwargs):
    """Return the ID of each calibration type to use for one night.

    For every calibration type in the master calibration file, select the
    row(s) whose MJD range ``mjd1 <= mjd <= mjd2`` contains ``mjd``.  If
    several rows match, the last one in the file wins (printing a note if
    ``verbose``).  This is how the pipeline decides, for example, which
    dark, flat, BPM, sparse PSF and LSF to use for the exposures of a night.
    This calls :func:`apogee_drp.apred.mkcal.getcal`.

    Parameters
    ----------
    calfile : str
        Path of the master calibration file (see :func:`readcal`).  The
        file is read again on every call.
    mjd : int
        The MJD (SJD at APO/LCO) of the night.
    verbose : bool, optional
        Print a note when more than one row matches.  Default True.

    Returns
    -------
    caldict : OrderedDict of str to str, list or None
        Calibration type to the ``name`` of the matching row, as a string
        (e.g. ``{"dark": "15640003", "flat": "02410013", ...}``).  None if
        no row matches.  ``badfiber`` and ``fixfiber`` are expanded with
        :func:`getnums` into fiber numbers.  ``sparsegrid`` is always None.

    See Also
    --------
    readcal : Read all rows of the file.
    readcalstr : The same selection on one table, returning an int.

    Examples
    --------
    >>> import os
    >>> from apogee_drp.apred.cal import getcal
    >>> calfile = os.path.expandvars("$APOGEE_DRP_DIR/data/cal/apogee-n.par")
    >>> cals = getcal(calfile, 61377)
    Multiple cal products found for mjd 61377 will use last: 53550048
    >>> cals["dark"], cals["bpm"], cals["lsf"]
    ('53540002', '53540002', '53780015')
    """
    from apogee_drp.apred.mkcal import getcal as implementation
    return implementation(*args, **kwargs)


def getnums(*args, **kwargs):
    """Expand a frame list string such as ``"1000-1003,1010"`` into numbers.

    This is the format of the ``frames`` columns in the master calibration
    file.  Comma-separated items are kept in order, and an item
    ``aaa-bbb`` becomes every integer from aaa to bbb inclusive.  Calls
    :func:`apogee_drp.apred.mkcal.getnums`.

    Parameters
    ----------
    numlist : str, sequence of str, or None
        The frame list.  If a 1-element list or array is given, its first
        element is used.  No spaces are allowed around the separators.

    Returns
    -------
    nums : list of int or None
        The frame numbers, or None if ``numlist`` is None.

    Raises
    ------
    ValueError
        If an item is not an integer or an ``int-int`` range.

    Examples
    --------
    >>> getnums("15640003-15640006,15640010")
    [15640003, 15640004, 15640005, 15640006, 15640010]
    >>> getnums("2410058")
    [2410058]
    """
    from apogee_drp.apred.mkcal import getnums as implementation
    return implementation(*args, **kwargs)


def readcalstr(records, mjd, *, verbose=True):
    """Return the name of the calibration valid at ``mjd`` from one table.

    Python version of IDL ``readcalstr``.  Same selection as
    :func:`getcal` but on a single table: the last row with
    ``mjd1 <= mjd <= mjd2`` wins, and the name is converted to an int when
    possible.

    Parameters
    ----------
    records : numpy structured array or None
        One calibration table from :func:`readcal`, e.g.
        ``readcal(calfile)["dark"]``.  Must have ``mjd1``, ``mjd2`` and
        ``name`` fields.
    mjd : int
        MJD to look up.
    verbose : bool, optional, keyword-only
        Print a note when more than one row matches.  Default True.

    Returns
    -------
    name : int, str or 0
        The ``name`` of the selected row, with surrounding spaces removed:
        an int if it is all digits, otherwise a str.  0 if ``records`` is
        empty or no row covers ``mjd`` (the IDL convention for "none").

    Raises
    ------
    ValueError
        If ``records`` is missing the ``mjd1``, ``mjd2`` or ``name`` field.

    Examples
    --------
    >>> import numpy as np
    >>> rows = np.array([(55600, 56860, "12910009"), (56861, 99999, "15640003")],
    ...                 dtype=[("mjd1", int), ("mjd2", int), ("name", "U20")])
    >>> readcalstr(rows, 61377)
    15640003
    >>> readcalstr(rows, 50000)
    0
    """
    if records is None or len(records) == 0:
        return 0
    names = records.dtype.names
    if names is None or not {"mjd1", "mjd2", "name"}.issubset(names):
        raise ValueError("records must have mjd1, mjd2, and name fields")
    selected = np.flatnonzero(
        (mjd >= records["mjd1"]) & (mjd <= records["mjd2"])
    )
    if selected.size == 0:
        return 0
    index = int(selected[-1])
    value = records["name"][index]
    if selected.size > 1 and verbose:
        print(
            f"Multiple cal products found for mjd {mjd}; "
            f"will use last: {value}"
        )
    if isinstance(value, bytes):
        value = value.decode().strip()
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value
    return value.item() if isinstance(value, np.generic) else value


__all__ = ["getcal", "getnums", "readcal", "readcalstr"]

