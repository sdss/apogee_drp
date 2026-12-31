"""Containers for the calibration products, one per file.

Each holds the arrays of one file under names that say what they are;
the HDU each comes from is in :mod:`apogee_drp.datamodel.layouts`.  Most
products have one file per chip, read as a
:class:`~apogee_drp.datamodel.frame.ChipSet` of these.

Shapes are as in memory: per-fiber coefficient arrays are (nfiber,
ncoef), images (ny, nx) = (2048, 2048), spectra (nfiber, npix).  Every
container also has ``header`` (primary header), ``filename``, ``extra``
(HDUs the layout doesn't name) and ``io`` (what was read, see
:class:`~apogee_drp.datamodel.fitsio.IOInfo`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

import numpy as np
from astropy.io import fits
from astropy.table import Table

from .fitsio import FileData


def _header():
    return field(default_factory=fits.Header)


def _extra():
    return field(default_factory=dict)


@dataclass
class BPM(FileData):
    """Bad pixel mask (apBPM).  ``mask``: (2048, 2048) int16 bits."""

    mask: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class DarkCal(FileData):
    """Dark (apDark).

    ``dark``: dark current of each read, (nread, 2048, 2048); ``chisq``:
    chi-squared of the fit, same shape; ``mask``: (2048, 2048) uint8.
    """

    dark: np.ndarray | None = None
    chisq: np.ndarray | None = None
    mask: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class DarkRate(FileData):
    """Dark rate image (apDarkRate).  ``rate``: (2048, 2048)."""

    rate: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class Detector(FileData):
    """Detector properties (apDetector).

    ``readnoise`` and ``gain``: (4,), one per output; ``linearity``:
    linearity coefficients as stored, numpy (3, 4) = IDL (output,
    coefficient); ``refcoupling``: optional table of reference-correction
    weights, one row per output (see
    :mod:`apogee_drp.apred.cal.refcoupling`).
    """

    readnoise: np.ndarray | None = None
    gain: np.ndarray | None = None
    linearity: np.ndarray | None = None
    refcoupling: Any = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class FlatCal(FileData):
    """Detector flat (apFlat).

    ``flat``: pixel-to-pixel flat; ``specflat``: spectral flat; ``mask``:
    uint8; all (2048, 2048).
    """

    flat: np.ndarray | None = None
    specflat: np.ndarray | None = None
    mask: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class FluxCal(FileData):
    """Relative flux calibration (apFlux).

    ``relflux``: relative flux response, (nfiber, npix); ``throughput``:
    (nfiber,); ``refspec`` and ``medrefspec``: reference and median
    reference spectra, (npix,).
    """

    relflux: np.ndarray | None = None
    throughput: np.ndarray | None = None
    refspec: np.ndarray | None = None
    medrefspec: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class Littrow(FileData):
    """Littrow-ghost mask (apLittrow, chip b only).  ``mask``: (2048, 2048)."""

    mask: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class LSFCal(FileData):
    """Line spread function (apLSF).

    ``lsfcoef``: LSF parameters, (nfiber, npar); ``lsfarray``: LSF
    evaluated at each pixel, (nwidth, nfiber, npix).
    """

    lsfcoef: np.ndarray | None = None
    lsfarray: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class Persist(FileData):
    """Persistence mask (apPersist).

    ``mask``: (2048, 2048) int16, 1/2/4 for strong/medium/weak
    persistence; ``ratio``: the persistence ratio image it was made from.
    """

    mask: np.ndarray | None = None
    ratio: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class PersistModel(FileData):
    """Persistence trap model of one chip (apPersistModel).

    The calibration the persistence correction runs on (see
    :mod:`apogee_drp.apred.cal.persisttrap`).  ``taus``: (K,) release
    times of the trap families (s); ``pops``: one row per trap population
    with columns S0 (ADU), POW, TAU_C (s); ``pixels``: Y, X of the
    covered pixels; ``N``: (P, K, npix) trap amounts (ADU).  The primary
    header has IDLERATE, the release rate while the detector is idle
    relative to the rate during reads.  (The old IDL apPersistModel of
    chip c, a different format, is no longer used.)
    """

    taus: np.ndarray | None = None
    pops: Table | None = None
    pixels: Table | None = None
    N: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class PersistHist(FileData):
    """Nightly exposure history of one chip (apHist).

    What the persistence correction needs to know about every exposure of
    a night.  ``exposures``: one row per exposure in time order, with NUM,
    IMAGETYP, TSTART (Unix s), NREAD, READTIME (s) and LIT (whether it put
    light on the detector); ``rates``: one (2048, 2048) float32 image per
    lit exposure, in table order, the count rate in ADU per read (for a
    saturated pixel, the ramp's average including the saturated reads, as
    the trap model was fitted), stored compressed to 0.1 ADU; ``endstate``: the
    trap fill fractions (P, K, npix) at the end of the night (time ENDTIME
    in the header), which seed the next night.
    """

    exposures: Table | None = None
    endstate: np.ndarray | None = None
    rates: List[np.ndarray] = field(default_factory=list)
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class QuickSpectra(FileData):
    """Quick per-fiber extraction of a night's lit exposures, one chip (apHist1D).

    Made by the history step (:mod:`apogee_drp.apred.cal.history`,
    :mod:`apogee_drp.apred.cal.hist1d`) from the same count-rate images as
    apHist, before ap3d, so that ap3d can use every fiber's light in the
    same exposure (the Littrow ghost correction needs chips a, b and c).

    ``exposures``: one row per lit exposure, in time order: NUM, IMAGETYP,
    TSTART (Unix s), NREAD, DY (trace shift in rows measured on this
    exposure), DYOK (whether that shift was measured).  ``flux``,
    ``fluxsat``: (nexp, 300) float32, each fiber's summed count rate in ADU
    per read over columns 10-2037, with no flat field (rows in ap1D order,
    trace row of the apFiber); ``fluxsat`` replaces saturated pixels by their rate before
    saturation (read 2 - read 1).  ``nsat``, ``nbad``: (nexp, 300) int16,
    saturated and non-finite pixels in each aperture.  ``spec``: optional,
    one (300, 2048) float32 boxcar spectrum (ADU per read) per exposure.
    """

    exposures: Table | None = None
    flux: np.ndarray | None = None
    fluxsat: np.ndarray | None = None
    nsat: np.ndarray | None = None
    nbad: np.ndarray | None = None
    spec: List[np.ndarray] = field(default_factory=list)
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class TrapState(FileData):
    """Trap state at the start of one exposure (apTrapState).

    ``amplitudes``: (K, npix) float32 (stored compressed to 0.01 ADU), the charge (ADU) each trap family
    has left to release in each pixel covered by the apPersistModel named
    in the header (PMODEL); ap3d turns it into a per-read persistence
    model.  Header: NUM, TSTART, PMODEL, NREAD, READTIME.
    """

    amplitudes: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class PSFCal(FileData):
    """Trace and PSF of a dome flat (apPSF).

    ``traces``: one row per trace (PEAKY, FWHM, GCOEF, ...);
    ``image``: normalized PSF image, (2048, 2048); ``traceset`` and
    ``widthset``: trace-position and trace-width polynomial coefficients,
    (ntrace, ncoef), with FUNC/XMIN/XMAX in their headers
    (``io.headers``).
    """

    traces: Table | None = None
    image: np.ndarray | None = None
    traceset: np.ndarray | None = None
    widthset: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class EPSF(FileData):
    """Empirical PSF (apEPSF): one table per fiber.

    ``fibers``: list of one-row Tables with ``fiber``, ``cent`` (2048),
    ``lo``, ``hi`` and ``img`` (rows lo..hi of the profile, (nrow, 2048)).
    """

    fibers: List[Table] | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class PSFModel(FileData):
    """Model PSF (apPSFModel).

    ``profiles``: (nybin, nxbin, noffset), each normalized to unit area;
    ``labels``: mean x and y of each grid cell, (2, nybin, nxbin);
    ``offsets``: row offsets of the profile samples;
    ``halo``: optional table of the smooth halo, one row per column bin
    (``column``, ``knots``, ``wing``: the deblended sparse wing per row per
    unit core flux); its blur and scale are the HALOSIG and HALOAMP cards
    of the primary header.  Files made before 2026-12-30 have none.
    """

    profiles: np.ndarray | None = None
    labels: np.ndarray | None = None
    offsets: np.ndarray | None = None
    halo: Table | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class Sparse(FileData):
    """Sparse-pack images (apSparse, one file for all chips).

    ``images``: (3, 2048, 2048), chips a, b, c.
    """

    images: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class Trace(FileData):
    """Trace positions (apETrace, and apFiber with every fiber row
    filled).  ``trace``: y position of each trace at each column,
    (ntrace, 2048).
    """

    trace: np.ndarray | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class TelluricGrid(FileData):
    """Convolved telluric model grid (apTelluric).

    ``wavelength``: (nfiber, npix); ``models``: one array per airmass
    (AIRMASS in each HDU's header, ``io.headers["models"]``), each
    (nscale, nspecies, nfiber, npix) with species CH4, CO2, H2O.
    """

    wavelength: np.ndarray | None = None
    models: List[np.ndarray] | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class WaveCal(FileData):
    """Wavelength solution (apWave; also the daily apWave-<mjd>).

    ``wcoef``: wavelength coefficients, (nfiber, 14); ``wavelength``:
    (nfiber, npix); ``wavepars``: per-fiber fit parameters, (nfiber, 7);
    ``medrms``, ``medsig``: median residual RMS and sigma, (nfiber,
    ngroup); ``allpars``: the original parameters of every group,
    (nfiber, n); ``groups``: frame/group table (older files have none).
    """

    wcoef: np.ndarray | None = None
    wavelength: np.ndarray | None = None
    wavepars: np.ndarray | None = None
    medrms: np.ndarray | None = None
    medsig: np.ndarray | None = None
    allpars: np.ndarray | None = None
    groups: Table | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class WaveFPI(FileData):
    """FPI wavelength solution (apWaveFPI).

    ``wcoef``: (nfiber, 5); ``wavelength``: (nfiber, npix); ``fpiwave``:
    the FPI line wavelengths; ``fpilines``: every measured line.
    """

    wcoef: np.ndarray | None = None
    wavelength: np.ndarray | None = None
    fpiwave: Table | None = None
    fpilines: Table | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class LSFMonitor(FileData):
    """Per-night LSF width measurement of DailyLSF (apLSFMon-<FPI|ARC>-<refid>-<MJD>),
    one file for all chips.  ``monitor``: one row per fiber (fiber, status,
    sigma_offset[3], scale[3], nlines, chi2, nexp); the primary header has MJD,
    REFLSF, SOURCE, FRAMES, NFIBOK and MEDLINES.
    """

    monitor: Table | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()


@dataclass
class LineList(FileData):
    """A table of measured lines: apLines (arc lines) or apFPILines (FPI
    lines), one file for all chips.  ``lines``: one row per line.
    """

    lines: Table | None = None
    header: fits.Header = _header()
    filename: str = ""
    extra: dict[str, Any] = _extra()
