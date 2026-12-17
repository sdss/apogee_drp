"""The spectrum of one star: an apVisit file.

The three chips are rows: arrays are (3, npix), chips a, b, c, and the
coefficient arrays (3, ncoef).  The visit's row of apVisitSum is
``visit`` (a one-row Table with lower-case columns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table

from .fitsio import FileData


@dataclass
class StarSpectrum(FileData):
    """One star's spectrum on the three chips (apVisit).

    Attributes
    ----------
    flux, err : ndarray, shape (3, npix)
        Flux (1e-17 erg/s/cm^2/Ang) and its error.
    mask : ndarray of int, shape (3, npix)
        PIXMASK bits.
    wavelength : ndarray, shape (3, npix)
        Vacuum wavelengths (Ang).
    sky, skyerr, telluric, telluricerr : ndarray, shape (3, npix)
        Sky subtracted and telluric absorption divided out, with errors.
    wcoef, lsfcoef : ndarray, shape (3, ncoef)
        Wavelength and LSF coefficients of the star's fiber.
    visit : Table
        The visit's apVisitSum row.
    header : astropy.io.fits.Header
        Primary header (star ID, coordinates, S/N, ...).
    filename : str
    extra : dict
        HDUs the layout doesn't name.
    """

    flux: np.ndarray | None = None
    err: np.ndarray | None = None
    mask: np.ndarray | None = None
    wavelength: np.ndarray | None = None
    sky: np.ndarray | None = None
    skyerr: np.ndarray | None = None
    telluric: np.ndarray | None = None
    telluricerr: np.ndarray | None = None
    wcoef: np.ndarray | None = None
    lsfcoef: np.ndarray | None = None
    visit: Table | None = None
    header: fits.Header = field(default_factory=fits.Header)
    filename: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
