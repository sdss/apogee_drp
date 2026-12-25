"""APOGEE calibration builders and shared utilities.

Major calibration builders remain in their own modules.  Smaller routines are
organized by purpose in :mod:`index`, :mod:`detector`, :mod:`diagnostics`, and
:mod:`utils`.  Generic numerics are in :mod:`apogee_drp.utils.numerics`.
"""

from .detector import aplincorr
from .index import getcal, getnums, readcal, readcalstr
from .flatsmooth import flatsmooth


__all__ = [
    "aplincorr",
    "flatsmooth",
    "getcal",
    "getnums",
    "readcal",
    "readcalstr",
]
