"""Dithered exposures: pairing (IDL ``apditherpairs.pro``) and the history
of measured dither shifts.

APOGEE undersamples its spectra, so visits are taken in pairs of
exposures shifted by about half a pixel ("dithers").  Each pair is later
interlaced into one spectrum on a twice-finer pixel grid.

Run from a reduction's ``visit/<telescope>`` directory, this module writes
the dither-shift history (:func:`dither_history`)::

    python -m apogee_drp.apred.visit.dither
"""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
from typing import Sequence

import numpy as np


@dataclass
class ShiftRecord:
    """Dither shift and quality of one exposure (IDL ``shiftstr``).

    One per exposure of a visit, used to pair and combine the dithers.

    Attributes
    ----------
    index : int
        Position of the exposure in the plan (0-based).  -1 if unset.
    framenum : str
        Exposure number as an 8-digit string.
    shift : float
        Measured dither shift in pixels relative to the reference
        (first) exposure (header DITHSH).  999999 if unset.
    shifterr : float
        Its uncertainty (EDITHSH).  999999 if unset.
    shiftfit : ndarray, shape (2,)
        Shift at the detector center and its slope with fiber.
    chipshift : ndarray, shape (3, 2)
        Shift and error measured on each chip.
    chipfit : ndarray, shape (4,)
        Fit of the shift across chips.
    pixshift : float
        Median wavelength shift from the sky lines (MEDWSH), in pixels.
    sn : float
        Ranking statistic: median S/N of the brightest star for "single"
        plates, otherwise the median zeropoint, H + 2.5 log10(flux), of
        the science fibers.  -1 if it could not be computed.
    """

    index: int = -1
    framenum: str = ""
    shift: float = 999999.0
    shifterr: float = 999999.0
    shiftfit: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float32)
    )
    chipshift: np.ndarray = field(
        default_factory=lambda: np.zeros((3, 2), dtype=np.float32)
    )
    chipfit: np.ndarray = field(
        default_factory=lambda: np.zeros(4, dtype=np.float32)
    )
    pixshift: float = 0.0
    sn: float = -1.0


@dataclass
class DitherPair:
    """One pair of dithered exposures to combine (IDL ``pairstr``).

    Attributes
    ----------
    framename : ndarray of str, shape (2,)
        Exposure numbers as strings, ordered by increasing ``shift``
        (i.e. the larger measured shift first).
    framenum : ndarray of int, shape (2,)
        Same, as integers.
    oldshift : ndarray of float32, shape (2,)
        Measured dither shifts (pixels, relative to the reference
        exposure).
    shift : ndarray of float32, shape (2,)
        Shifts relative to the largest shift of the reference pair
        (the first pair).
    sn : ndarray of float32, shape (2,)
        Ranking statistic of each exposure (see ShiftRecord.sn).
    refshift : float32
        ``shift[0]``.
    relshift : float32
        Shift of the second exposure relative to the first.
    nused : ndarray of int, shape (2,)
        Number of pairs each exposure appears in.
    index : ndarray of int, shape (2,)
        Positions of the exposures in the input list.
    """

    framename: np.ndarray
    framenum: np.ndarray
    oldshift: np.ndarray
    shift: np.ndarray
    sn: np.ndarray
    refshift: np.float32
    relshift: np.float32
    nused: np.ndarray
    index: np.ndarray


def find_dither_pairs(
    shifts: Sequence[object],
    *,
    snsort: bool = False,
    minshift: float = 0.2,
    maxshift: float = 0.8,
    minsn: float = 3.0,
    verbose: bool = False,
) -> list[DitherPair]:
    """Pair the dithered exposures of a visit (IDL ``apditherpairs.pro``).

    Two exposures can be paired if the fractional part of their
    relative shift (truncated toward zero, as IDL ``FIX``; this matters
    for negative shifts) is at least ``minshift`` pixels.  Each exposure
    is used at most once.

    - Default order: going through the exposures in order, each unused
      exposure is paired with the next later unused one that is shifted
      enough, else an earlier one.
    - ``snsort``: exposures are taken from highest ``sn`` down, and the
      partner must also have fractional shift <= ``maxshift`` and
      ``sn > minsn``.

    The pair containing the largest shift is moved to the front and
    becomes the reference; all shifts are then made relative to it.
    Within a pair, the exposures are ordered by increasing ``shift``,
    which is decreasing measured shift.

    Parameters
    ----------
    shifts : sequence of ShiftRecord
        One per exposure, with ``framenum``, ``shift`` and ``sn``.
    snsort : bool, optional, keyword-only
        Pair the best exposures first (see above).  Default False.
    minshift : float, optional, keyword-only
        Smallest fractional shift to pair, in pixels.  Default 0.2.
    maxshift : float, optional, keyword-only
        Largest fractional shift (``snsort`` only).  Default 0.8.
    minsn : float, optional, keyword-only
        Lowest ``sn`` of a partner (``snsort`` only).  Default 3.
    verbose : bool, optional, keyword-only
        Print the pairing.  Default False.

    Returns
    -------
    pairs : list of DitherPair
        Reference pair first.

    Raises
    ------
    ValueError
        If there are fewer than 2 exposures or no pair can be made.

    Examples
    --------
    >>> from apogee_drp.apred.visit.dither import ShiftRecord
    >>> recs = [ShiftRecord(framenum=f"{61000010 + i}", shift=s, sn=50.0)
    ...         for i, s in enumerate([0.0, 0.5, 0.0, 0.5])]
    >>> [list(p.framenum) for p in find_dither_pairs(recs)]
    [[61000011, 61000010], [61000013, 61000012]]
    """

    nframes = len(shifts)
    if nframes < 2:
        raise ValueError("Only ONE frame input. Need at least TWO")

    names = np.asarray([row.framenum for row in shifts]).astype(str)
    numbers = names.astype(np.int64)
    shift_values = np.asarray([row.shift for row in shifts], dtype=np.float32)
    sn = np.asarray([row.sn for row in shifts], dtype=np.float32)
    nused = np.zeros(nframes, dtype=np.int64)

    if snsort:
        # IDL REVERSE(SORT()) puts the largest value first.
        order = np.argsort(sn, kind="stable")[::-1]
    else:
        order = np.arange(nframes)

    pairs: list[DitherPair] = []
    for position in range(nframes):
        index = int(order[position])
        if nused[index] != 0:
            continue
        relative = shift_values[order] - shift_values[index]
        fractional = relative - np.trunc(relative)
        shifted = np.abs(fractional) >= minshift
        if not np.any(shifted):
            if verbose:
                print(f"No frame shifted enough for {names[index]}")
            continue

        if snsort:
            passing = np.flatnonzero(
                shifted
                & (np.abs(fractional) <= maxshift)
                & (sn[order] > minsn)
                & (numbers[order] != numbers[index])
                & (nused[order] == 0)
            )
        else:
            passing = np.flatnonzero(
                shifted
                & (numbers[order] > numbers[index])
                & (nused[order] == 0)
            )
            if passing.size == 0:
                passing = np.flatnonzero(
                    shifted
                    & (numbers[order] < numbers[index])
                    & (nused[order] == 0)
                )
        if passing.size == 0:
            if verbose:
                print(f"No frame to pair with {names[index]}")
            continue

        partner = int(order[passing[0]])
        nused[index] += 1
        nused[partner] += 1
        oldshift = np.asarray(
            [shift_values[index], shift_values[partner]], dtype=np.float32
        )
        pair = DitherPair(
            framename=np.asarray([names[index], names[partner]]),
            framenum=np.asarray(
                [numbers[index], numbers[partner]], dtype=np.int64
            ),
            oldshift=oldshift.copy(),
            shift=oldshift.copy(),
            sn=np.asarray([sn[index], sn[partner]], dtype=np.float32),
            refshift=np.float32(0),
            relshift=np.float32(oldshift[1] - oldshift[0]),
            nused=np.zeros(2, dtype=np.int64),
            # IDL stores positions in shiftstr/allframes here.
            index=np.asarray([index, partner], dtype=np.int64),
        )
        pairs.append(pair)
        if verbose:
            print(f"Pairing {names[index]} with {names[partner]}")

    if not pairs:
        raise ValueError("NO PAIRS")

    pair_maxima = np.asarray([np.max(pair.shift) for pair in pairs])
    reference_pair = int(np.argmax(pair_maxima))
    if reference_pair:
        pairs.insert(0, pairs.pop(reference_pair))
    reference_shift = np.max(pairs[0].shift)
    for pair in pairs:
        pair.shift = np.asarray(reference_shift - pair.shift, dtype=np.float32)

    all_names = np.asarray([pair.framename for pair in pairs])
    for pair in pairs:
        pair.nused = np.asarray(
            [
                np.count_nonzero(all_names == pair.framename[0]),
                np.count_nonzero(all_names == pair.framename[1]),
            ],
            dtype=np.int64,
        )
        if pair.relshift > 0:
            pair.framename = pair.framename[::-1].copy()
            pair.framenum = pair.framenum[::-1].copy()
            pair.oldshift = pair.oldshift[::-1].copy()
            pair.shift = pair.shift[::-1].copy()
            pair.sn = pair.sn[::-1].copy()
            pair.nused = pair.nused[::-1].copy()
            pair.index = pair.index[::-1].copy()
        else:
            pair.relshift = np.float32(-pair.relshift)
        pair.refshift = np.float32(pair.shift[0])
    return pairs


dither_pairs = find_dither_pairs


def dither_history(pattern="*/*/5[789]??[0-9]/apPlate-a*.fits",
                   output="dither.dat", *, plot=True, verbose=True):
    """Collect the measured dither shifts of many visits.

    Reads the RELSHIFT column of the PAIR table and the visit mid-point
    (JD-MID) of every apPlate file that matches ``pattern``.  Files that
    can't be read, or have no PAIR table (undithered visits), are skipped.  Formerly ``apred/dither_history.py`` (and
    before that ``apred/shift.py``).

    Parameters
    ----------
    pattern : str, optional
        Glob pattern of the apPlate files (chip a).  Default
        ``"*/*/5[789]??[0-9]/apPlate-a*.fits"``, for the ``visit/<telescope>``
        directory of a reduction.
    output : str or None, optional
        Text file for the shifts, two columns (JD, shift).  Default
        ``"dither.dat"``; None writes nothing.
    plot : bool, optional, keyword-only
        Scatter-plot the shifts against JD with matplotlib.  Default True.
    verbose : bool, optional, keyword-only
        Print the number of files and each file read.  Default True.

    Returns
    -------
    jd : numpy.ndarray
        JD-MID of the visit of each shift.
    shift : numpy.ndarray
        The relative dither shift (RELSHIFT) of each pair, in pixels.
    """
    from ... import datamodel as dm

    files = glob.glob(pattern)
    jd, shift = [], []
    if verbose:
        print(len(files))
    for ifile, filename in enumerate(files):
        if verbose:
            print(ifile, filename)
        try:
            plate = dm.read_files("Plate", filename, fields=["pair"])
            for value in plate.extra["pair"]["relshift"]:
                jd.append(plate.header["JD-MID"])
                shift.append(value)
        except Exception:
            pass
    jd, shift = np.asarray(jd), np.asarray(shift)
    if plot:
        import matplotlib.pyplot as plt
        plt.scatter(jd, shift, marker="o", color="r", s=10)
    if output is not None:
        np.savetxt(output, np.vstack([jd, shift]).T)
    return jd, shift


if __name__ == "__main__":
    dither_history()

