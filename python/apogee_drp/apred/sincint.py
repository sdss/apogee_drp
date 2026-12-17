"""Backward-compatible alias for :mod:`apogee_drp.utils.sincint`.

The sinc interpolation routines moved to ``apogee_drp.utils.sincint``.  This
module re-exports them so that existing code importing
``apogee_drp.apred.sincint`` keeps working.  New code should import from
``apogee_drp.utils`` instead.
"""

from ..utils.sincint import *  # noqa: F401,F403
from ..utils.sincint import sincint  # noqa: F401
