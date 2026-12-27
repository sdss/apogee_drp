"""Run the ``makehist`` command for one night: the persistence history
(apHist and the apTrapState files; see :mod:`apogee_drp.apred.cal.history`)."""

from __future__ import annotations

import subprocess


def makehist(mjd, *, apred, telescope="apo25m", persistmodel=None, chips=None,
             dark=None, clobber=False, runner=subprocess.run):
    """Run ``makehist <mjd...> --apred <apred> --telescope <telescope>
    [--persistmodel <id>] [--chips <chips>] [--darkid <dark>] [--clobber]``.

    Parameters
    ----------
    mjd : int or sequence of int
        MJD(s) of the night(s); makehist runs them in time order.
    apred : str, keyword-only
        Reduction version.
    telescope : str, optional, keyword-only
        Default "apo25m".
    persistmodel : int, optional, keyword-only
        apPersistModel ID.  Default: from the master calibration index.
    chips : str, optional, keyword-only
        Chips, e.g. "b".  Default: those with the trap model.
    dark : int, optional, keyword-only
        apDark ID subtracted from the lit exposures.  Default: from the
        master calibration index.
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
    mjds = [mjd] if isinstance(mjd, (int, str)) else list(mjd)
    command = ["makehist"] + [f"{int(m):05d}" for m in mjds] + \
        ["--apred", str(apred), "--telescope", str(telescope)]
    if persistmodel is not None:
        command.extend(["--persistmodel", str(int(persistmodel))])
    if chips is not None:
        command.extend(["--chips", str(chips)])
    if dark is not None:
        command.extend(["--darkid", str(int(dark))])
    if clobber:
        command.append("--clobber")
    return runner(command, check=True)
