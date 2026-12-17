"""Backward-compatible alias for :func:`apogee_drp.apred.visit.dither.dither_history`.

The dither-shift history moved to :mod:`apogee_drp.apred.visit.dither`.  This
module keeps ``python -m apogee_drp.apred.dither_history`` working.  New code
should call :func:`apogee_drp.apred.visit.dither.dither_history`.
"""

from .visit.dither import dither_history


def main():
    """Write ``dither.dat`` and plot the shifts, as :func:`dither_history`.

    Returns
    -------
    None
    """
    dither_history()


if __name__ == "__main__":
    main()
