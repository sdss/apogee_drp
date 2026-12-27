"""Run the ``makehist`` command for one night: the persistence history
(apHist and the apTrapState files; see :mod:`apogee_drp.apred.cal.history`)."""

from __future__ import annotations

import subprocess


def makehist(mjd, *, apred, persistmodel, telescope="apo25m", chips="b", dark=None,
             clobber=False, runner=subprocess.run):
    """Run ``makehist <mjd> --apred <apred> --telescope <telescope> --chips <chips>
    --persistmodel <id> [--darkid <dark>] [--clobber]``.

    Parameters
    ----------
    mjd : int
        MJD of the night.
    apred : str, keyword-only
        Reduction version.
    persistmodel : int, keyword-only
        apPersistModel ID of the trap model.
    telescope : str, optional, keyword-only
        Default "apo25m".
    chips : str, optional, keyword-only
        Chips with a trap model, e.g. "b".  Default "b".
    dark : int, optional, keyword-only
        apDark ID subtracted from the lit exposures.  Default None.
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
    command = ["makehist", f"{int(mjd):05d}", "--apred", str(apred), "--telescope",
               str(telescope), "--chips", str(chips), "--persistmodel", str(int(persistmodel))]
    if dark is not None:
        command.extend(["--darkid", str(int(dark))])
    if clobber:
        command.append("--clobber")
    return runner(command, check=True)

