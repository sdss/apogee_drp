"""Sky subtraction and telluric correction of visit exposures.

- :mod:`.subtract`: :func:`sky_subtract` (IDL ``apskysub.pro``).
- :mod:`.telluric`: :func:`telluric_correct_frame` and its steps (IDL
  ``aptelluric.pro``).
- :mod:`.model`: plate-wide airglow model, the alternative sky method.

Used by :mod:`apogee_drp.apred.visit` for each exposure.
"""

from .model import (
    AirglowLine,
    AirglowModel,
    MeasuredSkyLine,
    evaluate_poly2d,
    load_airglow_lines,
    lsf_gh,
)
from .subtract import SkyMetrics, sky_subtract
from .telluric import (
    SPECIES,
    TelluricCorrection,
    TelluricFrameResult,
    TelluricSpatialFit,
    TelluricStarFit,
    apply_telluric_correction,
    evaluate_spatial_scales,
    fit_spatial_scales,
    fit_telluric_star,
    load_preconvolved_telluric,
    normalize_preconvolved_models,
    select_telluric_standards,
    telluric_correct_frame,
    telluric_transmission,
)

__all__ = [
    "AirglowLine",
    "AirglowModel",
    "MeasuredSkyLine",
    "SkyMetrics",
    "evaluate_poly2d",
    "load_airglow_lines",
    "lsf_gh",
    "sky_subtract",
    "SPECIES",
    "TelluricCorrection",
    "TelluricFrameResult",
    "TelluricSpatialFit",
    "TelluricStarFit",
    "apply_telluric_correction",
    "evaluate_spatial_scales",
    "fit_spatial_scales",
    "fit_telluric_star",
    "load_preconvolved_telluric",
    "normalize_preconvolved_models",
    "select_telluric_standards",
    "telluric_correct_frame",
    "telluric_transmission",
]
