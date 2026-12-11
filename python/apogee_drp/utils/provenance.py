"""Provenance cards and HISTORY lines for calibration products.

Every calibration builder records in its primary header which inputs it
used, which software and reduction versions made it, and who ran it where
and when, as the IDL ``apmk*`` routines do.  This module writes that block
in one place.
"""

from __future__ import annotations

import getpass
import platform
import socket
import time
from datetime import datetime
from typing import Any, Mapping

from . import utils

__all__ = ["add_provenance"]


def add_provenance(
    header: Any,
    program: str,
    cards: Mapping[str, tuple[Any, str]] | None = None,
    *,
    version: str | None = None,
    style: str = "datetime",
) -> None:
    """Add input, version and execution provenance to a FITS header.

    Parameters
    ----------
    header : astropy.io.fits.Header
        Header to update in place.
    program : str
        Prefix of the HISTORY lines (e.g. ``"flat"`` or ``"APMKDARK"``).
    cards : mapping, optional
        Product-specific cards written first, ``{key: (value, comment)}``
        (for example the dark file or calibration ID).
    version : str, optional
        Reduction version for the last HISTORY line; defaults to
        ``utils.reduction_version()``.
    style : {"datetime", "asctime"}
        HISTORY layout.  ``"datetime"``: local time with zone-aware
        formatting and ``python <version> <system> <machine>``.
        ``"asctime"``: ``time.asctime()`` and the platform string including
        the OS release, as the dark builders write it.
    """
    for key, (value, comment) in (cards or {}).items():
        header[key] = (value, comment)
    gitvers = utils.software_version()
    softvers = utils.reduction_version()
    header["V_APRED"] = (gitvers, "apogee software version")
    header["APRED"] = (softvers, "apogee reduction version")
    lead = f"{program}: "
    if style == "asctime":
        header.add_history(lead + time.asctime())
        header.add_history(lead + getpass.getuser() + " on " + socket.gethostname())
        header.add_history(
            lead + f"Python {platform.python_version()} {platform.system()} "
            f"{platform.release()} {platform.machine()}"
        )
    else:
        header.add_history(
            lead + datetime.now().astimezone().strftime("%a %b %d %H:%M:%S %Y")
        )
        header.add_history(lead + f"{getpass.getuser()} on {socket.gethostname()}")
        header.add_history(
            lead + f"Python {platform.python_version()} "
            f"{platform.system().lower()} {platform.machine()}"
        )
    header.add_history(
        lead + "APOGEE Reduction Pipeline Version: "
        + (softvers if version is None else str(version))
    )
