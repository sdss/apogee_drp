"""The steps of the visit reduction (ap1dvisit): ap1D exposures to apVisit spectra.

The driver is :func:`apogee_drp.apred.ap1dvisit.ap1dvisit` (what ``apred``
runs).  This package holds the steps it calls, in pipeline order, so each
can be compared with its IDL routine:

==========  ===============================================  =====================
Module      Does                                             IDL
==========  ===============================================  =====================
visit       Visit settings and file names from the apPlan    ap1dvisit.pro
models      VisitFrame and ChipFrame                         -
read        Read plugmap, ap1D, calibrations, apCframe       ap1dvisit.pro
shift       Dither shift between exposures                   apdithershift.pro
sky         Sky subtraction                                  apskysub.pro
airglow     Airglow line model (alternative sky method)      -
telluric    Telluric correction                              aptelluric.pro
io          apCframe files                                   apvisit_outcframe.pro
dither      Exposure shifts and dither pairs                 apditherpairs.pro
combine     Interlacing and combination                      apdithercomb.pro
flux        Approximate flux calibration                     ap1dfluxing.pro
output      apPlate and apVisit files                        apvisit_output.pro
summary     apVisitSum, apTellstar and database rows         ap1dvisit.pro
==========  ===============================================  =====================

Examples
--------
>>> from apogee_drp.apred.ap1dvisit import ap1dvisit
>>> ap1dvisit("apPlan-12345-61377.yaml", ingest=True)      # doctest: +SKIP
"""

from .models import ChipFrame, VisitFrame
from .visit import Visit
from .dither import DitherPair, ShiftRecord, dither_pairs, find_dither_pairs
from .combine import (
    CombinedSpectrum,
    combine_pair_frames,
    combine_spectra,
    convert_lsf_to_half_pixel,
    convert_wcoef_to_half_pixel,
    dither_combine,
    estimate_continuum,
    interlace_frame_pair,
    interlace_pair,
    sinc_interlaced,
)
from .io import BADERR, read_cframes, write_cframes
from .flux import BADMASK, H_ZEROPOINT_FLAMBDA, flux_calibrate
from .shift import DitherShiftResult, LinePeak, dither_shift
from .sky import SkyMetrics, sky_subtract
from .telluric import load_preconvolved_telluric, telluric_correct_frame
from .output import (
    VisitProductResult,
    build_visit_hdul,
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
    "VisitFrame",
    "VisitProductResult",
    "build_visit_hdul",
    "combine_pair_frames",
    "combine_spectra",
    "convert_lsf_to_half_pixel",
    "convert_wcoef_to_half_pixel",
    "dither_combine",
    "dither_pairs",
    "dither_shift",
    "estimate_continuum",
    "find_dither_pairs",
    "flux_calibrate",
    "interlace_frame_pair",
    "interlace_pair",
    "load_preconvolved_telluric",
    "read_cframes",
    "sinc_interlaced",
    "sky_subtract",
    "telluric_correct_frame",
    "write_cframes",
    "write_plate_products",
    "write_visit_products",
]
