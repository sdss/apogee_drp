"""Group arc solutions into multi-night wavelength groups (IDL ``run_multi_apwavecal.pro``)."""

from __future__ import annotations

import numpy as np


def build_multiwave_lines(wave_ids, mjds, psf_by_wave, *,
                          shutdown_mjds=(55800, 56130, 56512, 56876,
                                         57230, 57600, 57966, 58335),
                          max_solutions=10, max_days=15):
    """Group arc wave solutions into multi-night sets and format calibration lines.

    Same rules as IDL ``run_multi_apwavecal.pro``.  Arcs are sorted by
    MJD and split at the instrument shutdowns (warm-ups, after which the
    wavelengths change).  Within each period, consecutive groups are
    made of up to ``max_solutions`` arcs within ``max_days`` of the
    group's first arc.  A group is written only if its first arc has a
    PSF in ``psf_by_wave``.

    Parameters
    ----------
    wave_ids : array-like of int
        Exposure numbers of the arc wave solutions.
    mjds : array-like of int
        MJD of each.
    psf_by_wave : dict of int to int
        PSF calibration ID to use for each wave ID.
    shutdown_mjds : sequence of int, optional, keyword-only
        MJDs of the shutdowns that bound the periods.  Default: the
        APOGEE-N shutdowns from 55800 to 58335.
    max_solutions : int, optional, keyword-only
        Most arcs per group.  Default 10.
    max_days : int, optional, keyword-only
        Longest time span of a group, in days.  Default 15.

    Returns
    -------
    lines : list of str
        One master-calibration-file line per group:
        ``"wave <mjd1> <mjd2> <name> <frames> <psfid>"``, where name is the
        first 4 digits of the first arc followed by ``0000``.

    Examples
    --------
    >>> build_multiwave_lines([2390007, 2390008], [55810, 55811],
    ...                       {2390007: 2390006})
    ['wave   55810 55811 02390000 02390007,02390008 2390006']
    """
    ids = np.asarray(wave_ids, dtype=int)
    dates = np.asarray(mjds, dtype=int)
    order = np.argsort(dates)
    ids, dates = ids[order], dates[order]
    lines = []
    boundaries = np.asarray(shutdown_mjds)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        period = np.flatnonzero((dates >= lo) & (dates <= hi))
        cursor = 0
        while cursor < period.size:
            start = dates[period[cursor]]
            candidates = period[cursor : cursor + max_solutions]
            selected = candidates[dates[candidates] <= start + max_days]
            if selected.size == 0:
                break
            frames = ids[selected]
            psfid = psf_by_wave.get(int(frames[0]))
            if psfid is not None:
                name = f"{int(frames[0]):08d}"[:4] + "0000"
                frame_text = ",".join(f"{value:08d}" for value in frames)
                lines.append(
                    f"wave   {dates[selected].min()} {dates[selected].max()} "
                    f"{name} {frame_text} {int(psfid)}"
                )
            cursor += selected.size
    return lines


def run_multi_apwavecal(*args, outfile="mwave.par", **kwargs):
    """Make the multi-night wave groups and write them to a file.

    Parameters
    ----------
    *args, **kwargs
        Passed to :func:`build_multiwave_lines`.
    outfile : str or Path, optional, keyword-only
        File to write, one line per group.  Default ``"mwave.par"``.

    Returns
    -------
    lines : list of str
        The lines written.
    """
    from pathlib import Path

    lines = build_multiwave_lines(*args, **kwargs)
    Path(outfile).write_text("\n".join(lines) + ("\n" if lines else ""),
                             encoding="utf-8")
    return lines

