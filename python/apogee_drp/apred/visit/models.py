"""Frames used by the visit reduction.

These now live in :mod:`apogee_drp.datamodel.frame`; ``VisitFrame`` is
the old name of :class:`~apogee_drp.datamodel.frame.Frame`.
"""

from ...datamodel.frame import CHIPS, ChipFrame, Frame

VisitFrame = Frame

__all__ = ["CHIPS", "ChipFrame", "Frame", "VisitFrame"]
