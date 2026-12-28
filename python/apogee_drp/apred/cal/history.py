"""Nightly persistence history: apHist and the per-exposure apTrapState files.

Persistence in an exposure depends on the light the detector saw earlier,
often in other exposures of the same night (and the previous evening).
ap3d reduces each exposure on its own, in any order, so it cannot work
that out itself.  This step does it once per chip and night, after the
master calibrations exist and before any exposure of the night goes
through ap3d:

1. **List the night's exposures** from the raw files (apR / asR): number,
   IMAGETYP, start time, number of reads and read time, in time order.
2. **Measure each lit exposure** (flats, arcs, dome flats, science): a
   quick read-difference reduction with ap3d's own reader and reference
   correction, minus the dark ramp, gives the count rate image in ADU per
   read: (last read - read 1 - dark) / (nread - 1).  No ramp fit, CR
   repair or linearity correction (linearity is off by decision).  For a
   saturated pixel this rate is low (its ramp stops growing); that is how
   the trap model was fitted, so it is kept that way here.
3. **Write apHist-<chip>-<mjd>**: the exposure table and the rate images.
4. **Run the trap model through the night** (``persisttrap``), starting
   from the end state of the last night with an apHist (up to 14 nights
   back; else from empty traps): before each exposure, the idle gap since the last one
   drains the traps; the trap state at the start of the exposure is
   written as **apTrapState-<chip>-<num>** (emission amplitudes of the
   covered pixels); then the exposure itself fills (lit) or drains
   (dark) the traps.
5. **Store the end-of-night state** in apHist (ENDSTATE), to seed the
   next night.

Only chips with an apPersistModel get a history (chip c of APOGEE-1 and
chip b of SDSS-V APO today); for other chips this step does nothing.

The model and measurements are in ``docs/design/persistence.md``.

Example
-------
>>> from apogee_drp.utils.apload import ApLoad
>>> load = ApLoad(apred="daily", telescope="apo25m")      # doctest: +SKIP
>>> build_history(60300, "b", load, persistmodel=60000)   # doctest: +SKIP
"""

from __future__ import annotations

import glob
import os
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ... import datamodel as dm
from . import persisttrap as pt

__all__ = ["list_exposures", "exposure_rate", "run_night", "build_history",
           "night_calibrations", "trap_chips", "split_runs"]

READTIME = pt.READTIME  # s per read (APOGEE detectors, all eras)


# ---------------------------------------------------------------------------
# 1. The night's exposures
# ---------------------------------------------------------------------------
def _tstart(header):
    """Exposure start (Unix s) from DATE-OBS."""
    s = str(header["DATE-OBS"]).replace("Z", "")
    fmt = "%Y-%m-%dT%H:%M:%S.%f" if "." in s else "%Y-%m-%dT%H:%M:%S"
    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()


def _raw_header(filename):
    """Primary header of a raw file, with the first extension's cards
    added (APZ primary headers can lack some of them)."""
    with fits.open(filename, memmap=False) as hdul:
        header = hdul[0].header.copy()
        if len(hdul) > 1:
            header.extend(hdul[1].header, update=False, unique=True)
    return header


def list_exposures(rawdir, chip, prefix="ap"):
    """Table of a night's exposures for one chip, in time order.

    Columns: NUM, IMAGETYP, TSTART (Unix s), NREAD, READTIME (s), LIT,
    and FILE (the raw file; not written to apHist).
    """
    rows = []
    for f in sorted(glob.glob(os.path.join(rawdir, f"{prefix}R-{chip}-*.apz"))):
        h = _raw_header(f)
        if "DATE-OBS" not in h or "NREAD" not in h:
            continue
        typ = str(h.get("IMAGETYP", "")).strip().upper()
        nread = int(h["NREAD"])
        rt = READTIME  # the same for every APOGEE era
        rows.append(dict(NUM=int(os.path.basename(f).split("-")[2][:8]), IMAGETYP=typ,
                         TSTART=_tstart(h), NREAD=nread, READTIME=rt,
                         LIT=typ in pt.LIT_TYPES, FILE=f))
    rows.sort(key=lambda r: r["TSTART"])
    names = ["NUM", "IMAGETYP", "TSTART", "NREAD", "READTIME", "LIT", "FILE"]
    return Table(rows=[[r[n] for n in names] for r in rows], names=names) if rows \
        else Table(names=names, dtype=[int, str, float, int, float, bool, str])


# ---------------------------------------------------------------------------
# 2. The rate image of a lit exposure
# ---------------------------------------------------------------------------
def exposure_rate(filename, dark_cube=None, *, verbose=False):
    """Count rate (ADU per read) of a raw exposure, (2048, 2048) float32.

    (last read - read 1) after the reference correction, minus the same
    reads of the dark ramp, over (nread - 1).
    """
    from ..ap3d import load_raw_ramp, reference_correct
    cube, header = load_raw_ramp(filename, verbose=verbose)
    corrected = reference_correct(cube, header, verbose=verbose)[0]
    nread = corrected.shape[0]
    total = corrected[-1].astype(np.float32) - corrected[0].astype(np.float32)
    if dark_cube is not None:
        total -= (dark_cube[nread - 1] - dark_cube[0]).astype(np.float32)
    return total / max(nread - 1, 1)


# ---------------------------------------------------------------------------
# 4. The trap model through the night
# ---------------------------------------------------------------------------
def run_night(exposures, rates, model, start_state=None):
    """Trap states at the start of each exposure, and at the end of the night.

    Parameters
    ----------
    exposures : Table
        As from :func:`list_exposures` (time order).
    rates : list of (2048, 2048) arrays
        One per lit exposure, in table order.
    model : persisttrap.TrapModel
    start_state : persisttrap.TrapState, optional
        State at the end of the previous night; drained over the gap to
        the first exposure.  Default: empty traps.

    Returns
    -------
    amplitudes : list of (K, npix) float32 arrays, one per exposure
    end_state : persisttrap.TrapState
    """
    if len(exposures) == 0:
        return [], start_state
    state = start_state if start_state is not None else \
        pt.TrapState.empty(model, exposures["TSTART"][0])
    amplitudes, ilit = [], 0
    for row in exposures:
        # The detector was idle since the end of the last exposure.
        state = pt.idle(state, model, row["TSTART"] - state.t)
        amplitudes.append(pt.emission_amplitudes(state, model))
        if row["LIT"]:
            state = pt.read_lit(state, model, model.take(rates[ilit]),
                                row["NREAD"], row["READTIME"])
            ilit += 1
        else:
            state = pt.read_dark(state, model, row["NREAD"], row["READTIME"])
    return amplitudes, state


# ---------------------------------------------------------------------------
# Which trap model and dark a night uses
# ---------------------------------------------------------------------------
def night_calibrations(load, mjd):
    """(persistmodel ID or None, dark ID or None) for a night, from the
    master calibration index ($APOGEE_DRP_DIR/data/cal/<instrument>.par),
    the same lookup mkplan does for the night's plans."""
    from .mkcal import getcal
    calfile = os.path.join(os.environ["APOGEE_DRP_DIR"], "data", "cal",
                           load.instrument + ".par")
    cal = getcal(calfile, int(mjd), verbose=False)

    def ident(value):
        try:
            value = int(str(value).strip())
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None
    return ident(cal.get("persistmodel")), ident(cal.get("dark"))


def trap_chips(load, persistmodel):
    """Chips that have a trap-model apPersistModel with this ID.

    Old IDL-format apPersistModel files (no PMODEL = 'TRAP' card) do not
    count: the history step and ap3d ignore them.
    """
    if persistmodel is None:
        return ""
    chips = ""
    for chip in "abc":
        f = load.filename("PersistModel", mjd=int(persistmodel), chip=chip)
        if os.path.exists(f) and \
                str(fits.getheader(f).get("PMODEL", "")).strip().upper() == "TRAP":
            chips += chip
    return chips


def split_runs(mjds, ntask):
    """Split MJDs into runs for separate makehist commands.

    Consecutive nights stay together (each seeds the next, so one command
    does them in order).  If there are more than 2 x ntask runs,
    neighbouring runs are merged until there are not.
    """
    mjds = sorted(int(m) for m in mjds)
    if not mjds:
        return []
    runs = [[mjds[0]]]
    for mjd in mjds[1:]:
        if mjd == runs[-1][-1] + 1:
            runs[-1].append(mjd)
        else:
            runs.append([mjd])
    while len(runs) > 2 * max(int(ntask), 1):
        runs = [runs[i] + runs[i + 1] if i + 1 < len(runs) else runs[i]
                for i in range(0, len(runs), 2)]
    return runs


# ---------------------------------------------------------------------------
# The step: 1-5 for one chip and night
# ---------------------------------------------------------------------------
def build_history(mjd, chip, load, *, persistmodel, dark=None, clobber=False,
                  verbose=False):
    """Make apHist-<chip>-<mjd> and the night's apTrapState files.

    Parameters
    ----------
    mjd : int
    chip : str
    load : ApLoad
    persistmodel : int
        apPersistModel ID (an MJD) of this chip's trap model.
    dark : int, optional
        apDark ID whose ramp is subtracted from the lit exposures.
    clobber : bool
        Remake the files if they exist.

    Returns
    -------
    list of str: the files written (apHist first).
    """
    histfile = load.filename("Hist", mjd=mjd, chip=chip)
    if os.path.exists(histfile) and not clobber:
        if verbose:
            print(f"{histfile} exists; skipping")
        return []

    # Trap model of this chip.
    pmfile = load.filename("PersistModel", mjd=persistmodel, chip=chip)
    model = pt.model_from_file(dm.read_files("PersistModel", pmfile))

    # 1. The night's exposures.
    rawdir = os.path.dirname(load.filename("R", num=0, mjd=mjd, chip=chip))
    prefix = "ap" if load.instrument == "apogee-n" else "as"
    exposures = list_exposures(rawdir, chip, prefix=prefix)

    # 2. Rate images of the lit exposures.
    # The dark is only a small correction to these rates.  It may not
    # exist yet on a night whose own darks make it (the dark is built after
    # makehist, from persistence-free frames): then it is left out.
    dark_cube = None
    if dark is not None:
        darkfile = load.filename("Dark", num=dark, chip=chip)
        if os.path.exists(darkfile):
            from ..ap3d import read_calibrations
            dark_cube = read_calibrations(dark=darkfile)["dark"]
        else:
            print(f"makehist {mjd} {chip}: {darkfile} not found; rates not dark-subtracted")
            dark = None
    rates = [exposure_rate(row["FILE"], dark_cube, verbose=verbose)
             for row in exposures if row["LIT"]]

    # 4. Seed from the previous night's end state, then run the night.
    start = _previous_end_state(load, mjd, chip, model)
    amplitudes, end = run_night(exposures, rates, model, start)

    # 3 and 5. apHist, with the end-of-night state.
    hist = dm.PersistHist(exposures=exposures[[c for c in exposures.colnames if c != "FILE"]],
                          rates=[r.astype(np.float32) for r in rates])
    hist.header["CHIP"] = chip
    hist.header["MJD"] = int(mjd)
    hist.header["PMODEL"] = (int(persistmodel), "apPersistModel ID")
    hist.header["DARKID"] = (-1 if dark is None else int(dark), "apDark ID subtracted")
    if end is not None:
        hist.endstate = end.f.astype(np.float32)
        hist.header["ENDTIME"] = (end.t, "Unix time of ENDSTATE")
    written = dm.write_files(hist, "Hist", histfile)

    # 4. One apTrapState per exposure.
    for row, A in zip(exposures, amplitudes):
        ts = dm.TrapState(amplitudes=A)
        for key, value, comment in (("NUM", int(row["NUM"]), "exposure number"),
                                    ("TSTART", float(row["TSTART"]), "exposure start (Unix s)"),
                                    ("NREAD", int(row["NREAD"]), "reads"),
                                    ("READTIME", float(row["READTIME"]), "s per read"),
                                    ("PMODEL", int(persistmodel), "apPersistModel ID")):
            ts.header[key] = (value, comment)
        written += dm.write_files(ts, "TrapState",
                                  load.filename("TrapState", num=int(row["NUM"]), mjd=mjd,
                                                chip=chip))
    return written


MAXGAP = 14  # nights back to look for the last apHist (nights with no data have none)


def _previous_end_state(load, mjd, chip, model, maxgap=MAXGAP):
    """End state of the last night before ``mjd`` that has an apHist, or None.

    Looks back up to ``maxgap`` nights, so nights with no exposures (and so
    no apHist) do not break the chain; the idle drain over the gap is done
    by :func:`run_night` from ENDTIME.  The search stops at the first
    apHist found: if that one has no usable end state (or another trap
    model's), there is no seed.
    """
    for back in range(1, int(maxgap) + 1):
        prev = load.filename("Hist", mjd=int(mjd) - back, chip=chip)
        if os.path.exists(prev):
            break
    else:
        return None
    hist = dm.read_files("Hist", prev, fields=("endstate",))
    if hist.endstate is None or "ENDTIME" not in hist.header:
        return None
    f = np.asarray(hist.endstate, np.float32)
    if f.shape != model.N.shape:
        return None  # made with a different trap model
    return pt.TrapState(f, float(hist.header["ENDTIME"]))
