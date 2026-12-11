"""Pick the PSF calibration to use for an exposure (IDL ``getpsfcal``)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np


def _parse_psflibrary(output):
    """Parse the PSF ID from the "PSF FLAT RESULTS:" block of the psflibrary
    output (None if absent).
    """
    lines = output.splitlines()
    try:
        start = next(i for i, line in enumerate(lines)
                     if line.startswith("PSF FLAT RESULTS:"))
    except StopIteration:
        return None
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        fields = line.split()
        if len(fields) >= 2 and fields[1].isdigit():
            return int(fields[1])
    return None


def getpsfcal(
    num,
    *,
    mjd,
    telescope,
    psf_files=(),
    psflibrary=None,
    exposure_rows=(),
    makecal_func=None,
    verify_files_func=None,
    unlock=False,
):
    """Choose the PSF calibration to extract an exposure with.

    Python version of IDL ``getpsfcal.pro``.  Since the FPS era (MJD >=
    59556) the fiber positions change from field to field, so the PSF
    has to match the exposure.  The choice is made in this order:

    1. If ``psflibrary`` (by default, for MJD >= 59556): run the
       ``psflibrary <observatory> --ims <num>`` command, which picks the
       library dome flat whose traces best match the exposure, and return
       the ID from its "PSF FLAT RESULTS:" output.
    2. Otherwise, or if that fails: of the existing PSF files in
       ``psf_files``, the one whose ID is closest to ``num``.
    3. Otherwise: the QUARTZFLAT exposure in ``exposure_rows`` closest to
       ``num``.  Its PSF is built with ``makecal_func`` and checked with
       ``verify_files_func``.

    The caller supplies the file list, exposure list and functions, so
    this function does no database or path lookups itself and can be
    tested on its own.

    Parameters
    ----------
    num : int or array-like of int
        Exposure number; only the first value is used.
    mjd : int, keyword-only
        MJD of the exposure.
    telescope : str, keyword-only
        ``"apo25m"`` or ``"lco25m"``; the first three letters are passed
        to ``psflibrary``.
    psf_files : sequence of str, optional, keyword-only
        Paths of existing apPSF files to choose from (step 2).
    psflibrary : bool, optional, keyword-only
        Use the PSF library (step 1).  Default None: True for MJD >=
        59556.
    exposure_rows : sequence of mapping, optional, keyword-only
        The night's exposures, with ``num`` and ``exptype`` (step 3).
    makecal_func : callable, optional, keyword-only
        ``makecal_func(psf=id, unlock=unlock)`` to build the chosen PSF in
        step 3.  Without it step 3 returns -1.
    verify_files_func : callable, optional, keyword-only
        ``verify_files_func(id) -> bool``: check the PSF was built.
    unlock : bool, optional, keyword-only
        Passed to ``makecal_func``.  Default False.

    Returns
    -------
    psfid : int
        The chosen PSF calibration ID, or -1 if none was found or built.
    """
    num = int(np.atleast_1d(num)[0])
    fps = int(mjd) >= 59556
    if psflibrary is None:
        psflibrary = fps
    if psflibrary:
        observatory = telescope[:3].lower()
        result = subprocess.run(
            ["psflibrary", observatory, "--ims", str(num)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0:
            selected = _parse_psflibrary(result.stdout)
            if selected is not None:
                return selected

    candidates = []
    for item in psf_files:
        path = Path(item)
        match = re.search(r"PSF-[abc]-([0-9]{8})", path.name, re.IGNORECASE)
        if match:
            candidates.append((int(match.group(1)), item))
    if candidates:
        ids = np.array([item[0] for item in candidates])
        return int(ids[np.argmin(np.abs(ids - num))])

    rows = [
        row for row in exposure_rows
        if str(row["exptype"]).upper() == "QUARTZFLAT"
    ]
    if not rows:
        return -1
    ids = np.asarray([int(row["num"]) for row in rows])
    selected = int(ids[np.argmin(np.abs(ids - num))])
    if makecal_func is None:
        return -1
    makecal_func(psf=selected, unlock=unlock)
    if verify_files_func is not None and not verify_files_func(selected):
        return -1
    return selected

