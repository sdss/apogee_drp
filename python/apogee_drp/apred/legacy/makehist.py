"""Run the ``makehist`` command for one night (nightly dark-current histograms)."""

from __future__ import annotations

import subprocess


def makehist(mjd, *, apred, dark=None, clobber=False, runner=subprocess.run):
    """Run ``makehist <mjd> --apred <apred> [--darkid <dark>] [--clobber]``.

    Parameters
    ----------
    mjd : int
        MJD of the night.
    apred : str, keyword-only
        Reduction version.
    dark : int, optional, keyword-only
        Dark calibration ID to compare with.  Default None.
    clobber : bool, optional, keyword-only
        Remake the products.  Default False.
    runner : callable, optional, keyword-only
        Function used to run the command, ``subprocess.run`` by default
        (replaceable for tests).

    Returns
    -------
    result : subprocess.CompletedProcess
        The result of ``runner``.

    Raises
    ------
    subprocess.CalledProcessError
        If the command fails.
    """
    command = ["makehist", f"{int(mjd):05d}", "--apred", str(apred)]
    if dark is not None:
        command.extend(["--darkid", str(int(dark))])
    if clobber:
        command.append("--clobber")
    return runner(command, check=True)

