"""The steps of the visit reduction (ap1dvisit): ap1D exposures to apVisit spectra.

The driver is :func:`apogee_drp.apred.ap1dvisit.ap1dvisit` (what ``apred``
runs).  This package holds the steps it calls, in pipeline order, so each
can be compared with its IDL routine:

==========  ===============================================  =====================
Module      Does                                             IDL
==========  ===============================================  =====================
visit       Visit settings and file names from the apPlan    ap1dvisit.pro
read        Read plugmap, ap1D, calibrations, apCframe       ap1dvisit.pro
shift       Dither shift between exposures                   apdithershift.pro
sky         Sky subtraction                                  apskysub.pro
airglow     Airglow line model (alternative sky method)      -
telluric    Telluric correction                              aptelluric.pro
dither      Exposure shifts, dither pairs, shift history     apditherpairs.pro
sinc        Sinc interpolation, interlacing of one pair      sincinterlaced.pro
combine     Pair and final combination                       apdithercomb.pro
flux        Approximate flux calibration                     ap1dfluxing.pro
output      apCframe, apPlate and apVisit files              apvisit_outcframe.pro,
                                                             apvisit_output.pro
summary     apVisitSum, apTellstar and database rows         ap1dvisit.pro
==========  ===============================================  =====================

The frames are :class:`apogee_drp.datamodel.Frame` (three
:class:`~apogee_drp.datamodel.ChipFrame`), and every file is read and
written through :mod:`apogee_drp.datamodel`.

Examples
--------
>>> from apogee_drp.apred.ap1dvisit import ap1dvisit
>>> ap1dvisit("apPlan-12345-61377.yaml", ingest=True)      # doctest: +SKIP
"""

from ...datamodel.frame import ChipFrame, Frame
from .visit import Visit
from .dither import (DitherPair, ShiftRecord, dither_history, dither_pairs,
                     find_dither_pairs)
from .combine import (
    CombinedSpectrum,
    combine_pair_frames,
    combine_spectra,
    convert_lsf_to_half_pixel,
    convert_wcoef_to_half_pixel,
    dither_combine,
    estimate_continuum,
    interlace_frame_pair,
)
from .sinc import interlace_pair, sinc_interlaced
from .flux import BADMASK, H_ZEROPOINT_FLAMBDA, flux_calibrate
from .shift import DitherShiftResult, LinePeak, dither_shift
from .sky import SkyMetrics, sky_subtract
from .telluric import load_preconvolved_telluric, telluric_correct_frame
from .output import (
    BADERR,
    VisitProductResult,
    build_visit_spectrum,
    write_cframes,
    write_plate_products,
    write_visit_products,
)

__all__ = [
    "BADERR",
    "BADMASK",
    "ChipFrame",
    "CombinedSpectrum",
    "DitherPair",
    "DitherShiftResult",
    "H_ZEROPOINT_FLAMBDA",
    "LinePeak",
    "ShiftRecord",
    "SkyMetrics",
    "Visit",
    "Frame",
    "VisitProductResult",
    "build_visit_spectrum",
    "combine_pair_frames",
    "combine_spectra",
    "convert_lsf_to_half_pixel",
    "convert_wcoef_to_half_pixel",
    "dither_combine",
    "dither_history",
    "dither_pairs",
    "dither_shift",
    "estimate_continuum",
    "find_dither_pairs",
    "flux_calibrate",
    "interlace_frame_pair",
    "interlace_pair",
    "load_preconvolved_telluric",
    "sinc_interlaced",
    "sky_subtract",
    "telluric_correct_frame",
    "write_cframes",
    "write_plate_products",
    "write_visit_products",
]
