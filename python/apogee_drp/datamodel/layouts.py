"""The HDU layout of every APOGEE file type.

Each :class:`~apogee_drp.datamodel.fitsio.Layout` lists a file's HDUs in
order (``hdus[0]`` is the primary HDU) and the container it is read into.
The layouts follow the current production files; the reader also accepts
the older variants found in production (see :mod:`.fitsio`):

- files without EXTNAMEs (IDL), matched by position;
- old apLSF with LSFPARS in the primary HDU;
- old apWave with fewer, unnamed HDUs and no GROUPS TABLE;
- ap1D with or without WAVELENGTH/WAVEPARS/FPITABLE (and FLUXCAL, new);
- apVisit with HDU 11 the visit table (IDL) or FLUX CONVERSION (Python).

Names (``extname``) and header cards here are what is written for new
data; data read from a file is written back with the file's own headers.

``LAYOUTS`` maps the file type, as used with :func:`apogee_drp.datamodel.read`
(``"Cframe"``, ``"Flux"``, ...), to its layout.
"""

from __future__ import annotations

from typing import Dict

from .calibration import (BPM, EPSF, DarkCal, DarkRate, Detector, FlatCal,
                          FluxCal, LineList, Littrow, LSFCal, LSFMonitor, Persist, PersistHist,
                          PersistModel, PSFCal, QuickSpectra, TrapState,
                          PSFModel, Sparse, TelluricGrid, Trace, WaveCal,
                          WaveFPI)
from .fitsio import HDU, Layout
from .frame import ChipFrame
from .spectrum import StarSpectrum

EMPTY = HDU(None)

_PIXEL_FIBER = (("CTYPE1", "Pixel"), ("CTYPE2", "Fiber"))
_MASK_HISTORY = ("Explanation of BITWISE flag mask (OR combined)",
                 " 1 - bad pixels", " 2 - cosmic ray", " 4 - saturated",
                 " 8 - unfixable")
_WCOEF_HISTORY = ("Wavelength Coefficients to be used with PIX2WAVE.PRO:",
                  " 1 Global additive pixel offset", " 4 Sine Parameters",
                  " 7 Polynomial parameters")
_LSF_HISTORY = ("LSF Coefficients to be used with LSF_GH.PRO",)


def _spectra(*, coefficients_transposed: bool = True, units: str = "ADU",
             axis2: str = "Fiber", coef_axes=(("CTYPE1", "Fiber"), ("CTYPE2", "Parameters")),
             history: bool = False):
    """HDUs 1-10 of apCframe, apPlate and apVisit.

    The cards are those the pipeline writes for new data: ``units`` in the
    flux BUNITs, ``axis2`` as CTYPE2 of the spectra (Fiber, or Chip for
    apVisit), ``coef_axes`` as the CTYPEs of the coefficient arrays, and
    with ``history`` the explanatory HISTORY lines (apCframe only).
    """
    t = coefficients_transposed
    axes = (("CTYPE1", "Pixel"), ("CTYPE2", axis2))
    return (
        HDU("flux", "FLUX", dtype="f4", cards=axes + (("BUNIT", f"Flux ({units})"),)),
        HDU("err", "ERROR", dtype="f4",
            cards=axes + (("BUNIT", f"Flux Error ({units})"),)),
        HDU("mask", "MASK", dtype="i2",
            cards=axes + (("BUNIT", "Flag Mask (bitwise)"),),
            history=_MASK_HISTORY if history else ()),
        HDU("wavelength", "WAVELENGTH", dtype="f8",
            cards=axes + (("BUNIT", "Wavelength (Ang)"),)),
        HDU("sky", "SKY FLUX", dtype="f4", cards=axes + (("BUNIT", f"Sky ({units})"),)),
        HDU("skyerr", "SKY ERROR", dtype="f4",
            cards=axes + (("BUNIT", f"Sky Error ({units})"),)),
        HDU("telluric", "TELLURIC", dtype="f4", cards=axes + (("BUNIT", "Telluric"),)),
        HDU("telluricerr", "TELLURIC ERROR", dtype="f4",
            cards=axes + (("BUNIT", "Telluric Error"),)),
        HDU("wcoef", "WAVE COEFFICIENTS", dtype="f8", transpose=t,
            cards=tuple(coef_axes) + (("BUNIT", "Wavelength Coefficients"),),
            history=_WCOEF_HISTORY if history else ()),
        HDU("lsfcoef", "LSF COEFFICIENTS", dtype="f8", transpose=t,
            cards=tuple(coef_axes) + (("BUNIT", "LSF Coefficients"),),
            history=_LSF_HISTORY if history else ()),
    )


LAYOUTS: Dict[str, Layout] = {}


def _add(layout: Layout) -> Layout:
    LAYOUTS[layout.kind] = layout
    return layout


# --- Exposures and visits -------------------------------------------------

_add(Layout("2D", ChipFrame, (
    EMPTY,
    HDU("flux", "FLUX", dtype="f4", fill=0.0, cards=(("BUNIT", ("ADU", "Flux unit")),)),
    HDU("err", "ERROR", dtype="f4", fill=1.0e10,
        cards=(("BUNIT", ("ADU", "Uncertainty unit")),)),
    HDU("mask", "MASK", cards=(("BUNIT", ("bitwise", "Pixel flag mask")),),
        history=("Explanation of BITWISE flag mask", " 1 - bad pixels", " 2 - cosmic ray",
                 " 4 - saturated", " 8 - unfixable")),
    HDU("persist", "PERSIST CORRECTION", dtype="f4", optional=True,
        cards=(("BUNIT", ("ADU", "Persistence correction")),)),
), description="2D detector image of one exposure (ap3d)"))

_add(Layout("1D", ChipFrame, (
    EMPTY,
    HDU("flux", "FLUX", dtype="f4",
        cards=_PIXEL_FIBER + (("BUNIT", "Flux (ADU)"), ("EXTNAME", "FLUX"))),
    HDU("err", "ERROR", dtype="f4",
        cards=_PIXEL_FIBER + (("BUNIT", "Error (ADU)"), ("EXTNAME", "ERROR"))),
    HDU("mask", "MASK", dtype="i2",
        cards=_PIXEL_FIBER + (("EXTNAME", "MASK"), ("BUNIT", "Flag Mask (bitwise)")),
        history=_MASK_HISTORY),
    HDU("wavelength", "WAVELENGTH", dtype="f8", optional=True,
        cards=_PIXEL_FIBER + (("BUNIT", "Wavelength (Angstroms)"), ("EXTNAME", "WAVELENGTH"))),
    HDU("wcoef", "WAVECOEF", aliases=("WAVEPARS", "WAVE COEFFICIENTS"), dtype="f8",
        transpose=True, optional=True,
        cards=(("CTYPE1", "Pixel"), ("CTYPE2", "Parameters"),
               ("BUNIT", "Wavelength Coefficients"), ("EXTNAME", "WAVECOEF")),
        history=("Wavelength Coefficients to be used with PIX2WAVE.PRO:",
                 " 1 Global additive pixel offset", " 4 Sine Parameters",
                 " 7 Polynomial parameters (first is a zero-point offset",
                 "                     in addition to the pixel offset)")),
    HDU("fpitable", "FPITABLE", kind="table", optional=True, case="lower"),
    HDU("fluxcal", "FLUXCAL", dtype="f4", optional=True,
        cards=_PIXEL_FIBER + (("BUNIT", "Flux calibration (apFlux)"),)),
), description="calibrated extracted spectra of one exposure (calib1d; ap2d until M6)"))

# The FLUX, ERROR and MASK headers are those of the 1D layout, so calib1d
# carries them into the ap1D unchanged.
_add(Layout("1X", ChipFrame, (
    EMPTY,
    HDU("flux", "FLUX", dtype="f4",
        cards=_PIXEL_FIBER + (("BUNIT", "Flux (ADU)"), ("EXTNAME", "FLUX"))),
    HDU("err", "ERROR", dtype="f4",
        cards=_PIXEL_FIBER + (("BUNIT", "Error (ADU)"), ("EXTNAME", "ERROR"))),
    HDU("mask", "MASK", dtype="i2",
        cards=_PIXEL_FIBER + (("EXTNAME", "MASK"), ("BUNIT", "Flag Mask (bitwise)")),
        history=_MASK_HISTORY),
), description="extracted spectra of one exposure, not flux-calibrated and "
               "without wavelengths (2d)"))

_add(Layout("Cframe", ChipFrame, (EMPTY,) + _spectra(coef_axes=_PIXEL_FIBER, history=True) + (
    HDU("plugmap", "PLUGMAP", kind="table"),
    HDU("plugmap_header", "PLUGMAP HEADER", kind="table"),
    HDU("tellstar", "TELLURIC", kind="table"),
    HDU("shift", "SHIFT", kind="table"),
), description="calibrated spectra of one exposure (ap1dvisit)"))

_add(Layout("Plate", ChipFrame, (EMPTY,) + _spectra(units="10^-17 ergs/s/cm^2/Ang") + (
    HDU("plugmap", "PLUGMAP", kind="table"),
    HDU("plugmap_header", "PLUGMAP HEADER", kind="table"),
    HDU("shift", "SHIFT", kind="table"),
    HDU("pair", "PAIR", kind="table"),
    HDU("fluxcorr", "FLUX CONVERSION", dtype="f4", optional=True),
), description="combined spectra of all fibers of a visit (ap1dvisit)"))

_add(Layout("Visit", StarSpectrum, (EMPTY,) + _spectra(
    coefficients_transposed=False, units="10^-17 erg/s/cm^2/Ang", axis2="Chip") + (
    HDU("fluxcorr", "FLUX CONVERSION", dtype="f4", optional=True,
        cards=(("CTYPE1", "Pixel"), ("CTYPE2", "Chip"),
               ("BUNIT", "ADU to flux units conv factor (ergs/s/cm^2/A)"))),
    HDU("visit", "", kind="table", optional=True),
), chips=None, description="one star's visit spectrum (ap1dvisit)"))

# --- Detector calibrations --------------------------------------------------

_add(Layout("BPM", BPM, (HDU("mask", "BPM", dtype="i2"),),
            description="bad pixel mask"))
_add(Layout("Dark", DarkCal, (
    EMPTY,
    HDU("dark", "DARK", dtype="f4"),
    HDU("chisq", "CHI-SQUARED", dtype="f4"),
    HDU("mask", "MASK", dtype="u1"),
), description="dark current of each read"))
_add(Layout("DarkRate", DarkRate, (HDU("rate", "DARK RATE", dtype="f4"),),
            description="dark rate image"))
_add(Layout("Detector", Detector, (
    EMPTY,
    HDU("readnoise", "READNOISE", dtype="f4"),
    HDU("gain", "GAIN", dtype="f4"),
    HDU("linearity", "LINEARITY CORRECTION", aliases=("LINEARITY",), dtype="f4"),
    HDU("refcoupling", "REFCOUPLING", kind="table", optional=True, case="lower"),
), description="read noise, gain, linearity and reference-correction coupling of each output"))
_add(Layout("Flat", FlatCal, (
    EMPTY,
    HDU("flat", "FLAT", dtype="f4"),
    HDU("specflat", "SPECTRAL FLAT", dtype="f4"),
    HDU("mask", "MASK", dtype="u1"),
), description="detector flat"))
_add(Layout("Littrow", Littrow, (HDU("mask", "LITTROW MASK", aliases=("LITTROW",),
                                    dtype="i2"),),
            chips=("b",), description="Littrow-ghost mask (chip b)"))
_add(Layout("Persist", Persist, (
    HDU("mask", "PERSIST", dtype="i2"),
    HDU("ratio", "PERSIST_RATE", aliases=("RATIO",), dtype="f4"),
), description="persistence mask"))
_add(Layout("PersistModel", PersistModel, (
    HDU(None, cards=(("PMODEL", ("TRAP", "Persistence model type")),)),
    HDU("taus", "TAUS", dtype="f8", cards=(("BUNIT", "s"),)),
    HDU("pops", "POPULATIONS", kind="table", case="upper"),
    HDU("pixels", "PIXELS", kind="table", case="upper"),
    HDU("N", "TRAPS", dtype="f4", compress=("GZIP_2", 0.0),  # lossless
        cards=(("BUNIT", "ADU"),)),
), chips=("b", "c"), description="persistence trap model"))
_add(Layout("Hist", PersistHist, (
    EMPTY,
    HDU("exposures", "EXPOSURES", kind="table", case="upper"),
    HDU("endstate", "ENDSTATE", dtype="f4", optional=True),
    # One per lit exposure; a night of darks only has none.
    HDU("rates", "RATE", dtype="f4", repeat=True, optional=True, compress=("RICE_1", 0.1),
        cards=(("BUNIT", "ADU/read"),)),
), chips=("b", "c"), description="nightly exposure history for persistence"))
_add(Layout("Hist1D", QuickSpectra, (
    EMPTY,
    HDU("exposures", "EXPOSURES", kind="table", case="upper"),
    # A night with no lit exposures has none of the per-exposure arrays.
    HDU("flux", "FLUX", dtype="f4", optional=True, cards=(("BUNIT", "ADU/read"),)),
    HDU("fluxsat", "FLUXSAT", dtype="f4", optional=True, cards=(("BUNIT", "ADU/read"),)),
    HDU("nsat", "NSAT", dtype="i2", optional=True),
    HDU("nbad", "NBAD", dtype="i2", optional=True),
    HDU("spec", "SPEC", dtype="f4", repeat=True, optional=True, compress=("RICE_1", 0.01),
        cards=(("BUNIT", "ADU/read"),)),
), chips=("a", "b", "c"), description="quick per-fiber extraction of a night's lit exposures"))
_add(Layout("TrapState", TrapState, (
    EMPTY,
    HDU("amplitudes", "AMPLITUDES", dtype="f4", compress=("RICE_1", 0.01),
        cards=(("BUNIT", "ADU"),)),
), chips=("b", "c"), description="persistence trap state at the start of an exposure"))

# --- Traces and PSFs --------------------------------------------------------

_add(Layout("PSF", PSFCal, (
    EMPTY,
    HDU("traces", "TRACE", kind="table", case="lower"),
    HDU("image", "PSF", aliases=("PSF IMAGE",), dtype="f4"),
    HDU("traceset", "TRACESET", dtype="f8"),
    HDU("widthset", "WIDTHSET", dtype="f8"),
), description="traces and PSF of a dome flat"))
_add(Layout("EPSF", EPSF, (
    EMPTY,
    HDU("fibers", kind="table", repeat=True, case="lower"),
), description="empirical PSF, one table per fiber"))
_add(Layout("ETrace", Trace, (HDU("trace", "TRACE", aliases=("ETRACE",), dtype="f4"),),
            description="trace positions of a dome flat"))
_add(Layout("Fiber", Trace, (HDU("trace", "TRACE", aliases=("ETRACE",), dtype="f4"),),
            description="trace positions with a row for every fiber"))
_add(Layout("PSFModel", PSFModel, (
    HDU("profiles", "DATA", dtype="f8"),
    HDU("labels", "LABELS", dtype="f4"),
    HDU("offsets", "X", dtype="f4"),
    HDU("halo", "HALO", kind="table", optional=True, case="lower"),
), description="model PSF profiles and the smooth-halo wing"))
_add(Layout("Sparse", Sparse, (HDU("images", "SPARSE", dtype="f4"),),
            chips=None, description="sparse-pack images, chips a, b, c"))

# --- Spectral calibrations --------------------------------------------------

_add(Layout("Flux", FluxCal, (
    EMPTY,
    HDU("relflux", "RELATIVE FLUX", dtype="f4", cards=(("BUNIT", "Relative Flux"),)),
    HDU("throughput", "THROUGHPUT", dtype="f4", cards=(("BUNIT", "Throughput"),)),
    HDU("refspec", "REFERENCE SPECTRUM", dtype="f4"),
    HDU("medrefspec", "MEDIAN REFERENCE SPECTRUM",
        aliases=("MEDIUM REFERENCE SPECTRUM",), dtype="f4"),
), description="relative flux calibration"))
_add(Layout("LSF", LSFCal, (
    EMPTY,
    HDU("lsfcoef", "LSFPARS", dtype="f4", transpose=True),
    HDU("lsfarray", "LSF ARRAY", dtype="f4"),
), description="line spread function"))

_WAVE = (
    EMPTY,
    HDU("wcoef", "WAVEPARS", dtype="f8", transpose=True),
    HDU("wavelength", "WAVELENGTH", dtype="f8"),
    HDU("wavepars", "WAVE PARS", dtype="f8", transpose=True),
    HDU("medrms", "MEDIAN RMS", dtype="f8"),
    HDU("medsig", "MEDIAN SIG", dtype="f8"),
    HDU("allpars", "WAVE ORIGINAL ALLPARS", dtype="f8", transpose=True),
    HDU("groups", "GROUPS TABLE", kind="table", optional=True, case="lower"),
)
_add(Layout("Wave", WaveCal, _WAVE, description="wavelength solution"))
_add(Layout("DailyWave", WaveCal, _WAVE, root="Wave",
            description="daily wavelength solution (named by MJD)"))
_add(Layout("WaveFPI", WaveFPI, (
    EMPTY,
    HDU("wcoef", "WAVEPARS", dtype="f8", transpose=True),
    HDU("wavelength", "WAVELENGTH", dtype="f8"),
    HDU("fpiwave", "FPIWAVE", kind="table", case="lower"),
    HDU("fpilines", "FPILINES", kind="table", optional=True, case="lower"),
), description="FPI wavelength solution"))
_add(Layout("Telluric", TelluricGrid, (
    HDU("wavelength", "WAVELENGTH", dtype="f8"),
    HDU("models", "TELLURIC", dtype="f8", repeat=True),
), description="convolved telluric model grid, one HDU per airmass"))
_add(Layout("Lines", LineList, (EMPTY, HDU("lines", "LINES", kind="table", case="lower")),
            chips=None, description="measured arc lines"))
_add(Layout("FPILines", LineList, (EMPTY, HDU("lines", "FPILINES", kind="table",
                                               case="lower")),
            chips=None, description="measured FPI lines"))
_add(Layout("LSFMon", LSFMonitor, (EMPTY, HDU("monitor", "LSF_MONITOR", kind="table")),
            chips=None, description="DailyLSF per-night width measurement"))


def layout(kind: str) -> Layout:
    """The layout of a file type (case-insensitive, ``"ap"`` prefix allowed).

    Raises
    ------
    ValueError
        For an unknown file type.
    """
    key = str(kind).strip()
    if key[:2] in ("ap", "as") and len(key) > 2 and (key[2].isupper() or key[2].isdigit()):
        key = key[2:]
    for name, value in LAYOUTS.items():
        if name.lower() == key.lower():
            return value
    raise ValueError(f"unknown file type {kind!r}; expected one of: "
                     + ", ".join(LAYOUTS))
