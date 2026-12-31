"""Which fibers are dead or weak on a given night.

The dead fibers are read from the ``badfiber`` rows of the master calibration
files (``data/cal/apogee-n.par`` and ``apogee-s.par``), the same rows that
``mkplan`` copies into the plan files, so there is only one list to keep up to
date.  Weak fibers still give useful spectra, so they must not be in
``badfiber``; they are listed here in :data:`WEAK_FIBERS`.

All fiber numbers are fiberID, 1-300 (fiberID = 300 - detector row, with the
row counted from 0).
"""

import os
from functools import lru_cache

from apogee_drp.apred.cal.index import getnums, readcal

__all__ = ["WEAK_FIBERS", "FPI_FIBERS", "dead_ranges", "dead_fibers",
           "weak_fibers", "fpi_fibers", "fiber_status"]

# Last MJD of the open-ended rows in the calibration files
MJD_OPEN = 99999

# Fibers with throughput 0.05-0.5 of the median fiber that are still used:
# (first MJD, last MJD, fiberIDs).  Measured 2026-12-30 from dome flats.
WEAK_FIBERS = {
    'apo25m': [(58840, 59442, tuple(range(121, 181))),   # two unstable connectors
               (59556, 59743, (21,)),                    # died on 59744
               (59556, 60932, (289,)),
               (59556, MJD_OPEN, (18,))],
    'lco25m': [(57802, MJD_OPEN, (31, 61, 91, 180)),     # weak since first light
               (59814, 59852, (157,)),
               (59814, 60709, (183,)),
               (59853, 60709, (217,))],
}

# Fibers fed by the FPI, with little or no light in the dome flats by design:
# (first MJD, fiberIDs).  The dates are the first FPS nights, as in qa.isfps.
FPI_FIBERS = {'apo25m': (59557, (75, 225)), 'lco25m': (59809, (82, 213))}

_CALFILES = {'apo25m': 'apogee-n.par', 'lco25m': 'apogee-s.par'}


@lru_cache(maxsize=None)
def _read_ranges(calfile):
    """Read the ``badfiber`` rows of one file (cached; see `dead_ranges`)."""
    rows = readcal(calfile)['badfiber']
    if rows is None:
        return ()
    out = []
    for row in rows:
        fibers = tuple(sorted(int(f) for f in getnums(row['name']) if int(f) > 0))
        out.append((int(row['mjd1']), int(row['mjd2']), fibers))
    return tuple(out)


def dead_ranges(telescope, calfile=None):
    """Read the dated lists of dead fibers of one telescope.

    Parameters
    ----------
    telescope : str
        ``'apo25m'`` or ``'lco25m'``.  Other telescopes have no list.
    calfile : str, optional
        Master calibration file.  Default: the file of the telescope in
        ``$APOGEE_DRP_DIR/data/cal/``.

    Returns
    -------
    ranges : tuple of (int, int, tuple of int)
        First MJD, last MJD and fiberIDs of every ``badfiber`` row, in file
        order.  A row that says "none" (0) has an empty tuple.
    """
    if calfile is None:
        if telescope not in _CALFILES:
            return ()
        calfile = os.path.join(os.environ['APOGEE_DRP_DIR'], 'data', 'cal',
                               _CALFILES[telescope])
    return _read_ranges(str(calfile))


def dead_fibers(mjd, telescope, calfile=None):
    """Dead fibers on one night, from the ``badfiber`` rows.

    Parameters
    ----------
    mjd : int or str
        MJD of the night.
    telescope : str
        ``'apo25m'`` or ``'lco25m'``.
    calfile : str, optional
        Master calibration file (see `dead_ranges`).

    Returns
    -------
    fibers : set of int
        fiberIDs.  As in ``getcal``, only the last matching row counts.
    """
    match = [f for m1, m2, f in dead_ranges(telescope, calfile) if m1 <= int(mjd) <= m2]
    return set(match[-1]) if match else set()


def weak_fibers(mjd, telescope):
    """Weak but usable fibers on one night, from `WEAK_FIBERS`.

    Parameters
    ----------
    mjd : int or str
        MJD of the night.
    telescope : str
        ``'apo25m'`` or ``'lco25m'``.

    Returns
    -------
    fibers : set of int
        fiberIDs.
    """
    return {f for m1, m2, fibers in WEAK_FIBERS.get(telescope, [])
            if m1 <= int(mjd) <= m2 for f in fibers}


def fpi_fibers(mjd, telescope):
    """Fibers fed by the FPI on one night, from `FPI_FIBERS`.

    Parameters
    ----------
    mjd : int or str
        MJD of the night.
    telescope : str
        ``'apo25m'`` or ``'lco25m'``.

    Returns
    -------
    fibers : set of int
        fiberIDs; empty before the FPS era.
    """
    first, fibers = FPI_FIBERS.get(telescope, (MJD_OPEN, ()))
    return set(fibers) if int(mjd) >= first else set()


def fiber_status(fiber, telescope, calfile=None):
    """Present state and history of one fiber, for the monitor web page.

    Parameters
    ----------
    fiber : int
        fiberID.
    telescope : str
        ``'apo25m'`` or ``'lco25m'``.
    calfile : str, optional
        Master calibration file (see `dead_ranges`).

    Returns
    -------
    state : str
        ``'dead'``, ``'weak'`` or ``'normal'``, from the open-ended rows.
    history : list of str
        Text for each period the fiber was dead or weak, by date, e.g.
        ``'dead 60417-60932'`` or ``'dead since 61176'``.
    """
    fiber = int(fiber)
    state = 'normal'
    if fiber in weak_fibers(MJD_OPEN, telescope):
        state = 'weak'
    if fiber in dead_fibers(MJD_OPEN, telescope, calfile):
        state = 'dead'
    history = []
    for word, rows in (('weak', WEAK_FIBERS.get(telescope, [])),
                       ('dead', dead_ranges(telescope, calfile))):
        # Join rows that follow each other without a gap
        spans = []
        for m1, m2 in sorted((m1, m2) for m1, m2, fibers in rows if fiber in fibers):
            if spans and m1 <= spans[-1][1] + 1:
                spans[-1][1] = max(m2, spans[-1][1])
            else:
                spans.append([m1, m2])
        for m1, m2 in spans:
            if m2 >= MJD_OPEN:
                text = '%s since %d' % (word, m1)
            elif m1 == m2:
                text = '%s %d' % (word, m1)
            else:
                text = '%s %d-%d' % (word, m1, m2)
            history.append((m1, text))
    return state, [text for m1, text in sorted(history)]
