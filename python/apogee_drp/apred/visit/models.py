"""In-memory frames used by the visit reduction.

A :class:`VisitFrame` is one exposure (or a combined visit) on the three
detectors, each a :class:`ChipFrame`.  Arrays are (nfiber, npix): row i is
fiber index i (fiber ID = 300 - i), as elsewhere in the Python pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

import numpy as np
from astropy.io import fits

CHIPS = ("a", "b", "c")


@dataclass
class ChipFrame:
    """Spectra and calibrations of one chip (a, b or c) of one frame.

    ``error`` is an alias of ``err`` (the IDL spelling).

    Attributes
    ----------
    flux : ndarray, shape (nfiber, npix)
        Spectra.
    err : ndarray, shape (nfiber, npix)
        1-sigma errors.  Bad pixels have a large value (``BADERR``).
    mask : ndarray of int, shape (nfiber, npix)
        PIXMASK bits.
    header : astropy.io.fits.Header
        Header of the chip file.
    filename : str
        File it was read from, if any.
    wavelength : ndarray, shape (nfiber, npix), optional
        Wavelengths in Angstroms (vacuum).
    sky, skyerr : ndarray, optional
        Sky spectrum subtracted, and its error.
    skyscale : float, optional
        Scale applied to the sky spectrum by the sky subtraction.
    telluric, telluricerr : ndarray, optional
        Telluric absorption divided out, and its error.
    wcoef : ndarray, shape (nfiber, ncoef), optional
        Wavelength-solution coefficients per fiber.
    lsfcoef : ndarray, shape (nfiber, ncoef), optional
        LSF coefficients per fiber.
    wavefile, lsffile : str, optional
        Calibration files used.
    wave_dir : str, optional
        Directory of the wavelength calibration.
    """

    flux: np.ndarray
    err: np.ndarray
    mask: np.ndarray
    header: fits.Header = field(default_factory=fits.Header)
    filename: str = ""
    wavelength: np.ndarray | None = None
    sky: np.ndarray | None = None
    skyerr: np.ndarray | None = None
    telluric: np.ndarray | None = None
    telluricerr: np.ndarray | None = None
    wcoef: np.ndarray | None = None
    lsfcoef: np.ndarray | None = None
    wavefile: str | None = None
    lsffile: str | None = None
    wave_dir: str | None = None
    skyscale: float | None = None

    @property
    def error(self) -> np.ndarray:
        """Alias retained for routines translated with the IDL spelling."""

        return self.err

    @error.setter
    def error(self, value: np.ndarray) -> None:
        """Set the error array (alias of ``err``)."""
        self.err = value

    def validate(self) -> None:
        """Validate the required pixel arrays."""

        shape = np.asarray(self.flux).shape
        if np.asarray(self.err).shape != shape or np.asarray(self.mask).shape != shape:
            raise ValueError("flux, err, and mask must have identical shapes")
        if len(shape) != 2:
            raise ValueError("chip arrays must have shape (nfiber, npix)")


@dataclass
class VisitFrame:
    """One exposure, or a combined visit, on the three chips.

    Iterating gives the chips in order a, b, c; :meth:`chip` returns one
    chip by letter or index.  The header helpers (:meth:`header_value`,
    :meth:`add_header`, :meth:`add_history`) work on the chip headers.

    Attributes
    ----------
    chipa, chipb, chipc : ChipFrame
        The chips; a is the reddest, c the bluest.
    shift : dict
        Dither-shift result, the SHIFT table of an apCframe: ``type``,
        ``shiftfit`` (2), ``shifterr``, ``chipshift`` (3, 2) and
        ``chipfit`` (4).  Empty if not measured.
    tellstar : optional
        Telluric-star fit results of the exposure.
    metadata : dict
        Anything else, e.g. the plugmap (``"plugmap"``).
    """

    chipa: ChipFrame
    chipb: ChipFrame
    chipc: ChipFrame
    shift: Any = field(default_factory=dict)
    tellstar: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[ChipFrame]:
        """Iterate over the chips in a, b, c order."""
        return iter((self.chipa, self.chipb, self.chipc))

    def header_value(self, keyword: str, default: Any = None) -> Any:
        """Return a keyword from the chip-a header, or ``default``."""
        return self.chipa.header.get(keyword, default)

    def add_header(self, keyword: str, value: Any, comment: str | None = None) -> None:
        """Set a keyword in all three chip headers."""
        for chip in self:
            chip.header[keyword] = (value, comment) if comment else value

    def add_history(self, text: str) -> None:
        """Add a HISTORY line to all three chip headers."""
        for chip in self:
            chip.header.add_history(text)

    def chip(self, chip: str | int) -> ChipFrame:
        """Return a chip by letter or zero-based index."""

        name = CHIPS[chip] if isinstance(chip, int) else str(chip).lower()
        if name not in CHIPS:
            raise ValueError("chip must be 'a', 'b', 'c', or an index from 0 to 2")
        return getattr(self, f"chip{name}")

    def validate(self) -> None:
        """Validate every chip and require a common fiber count."""

        for chip in self:
            chip.validate()
        nfibers = {chip.flux.shape[0] for chip in self}
        if len(nfibers) != 1:
            raise ValueError("all chips must have the same number of fibers")

    def require(self, *names: str) -> tuple[list[ChipFrame], int, int]:
        """Validate the frame and check that each chip has the named arrays.

        Parameters
        ----------
        *names : str
            ChipFrame fields (e.g. ``"err"``, ``"sky"``, ``"telluric"``) that
            must be present on every chip with the same shape as ``flux``.

        Returns
        -------
        chips : list of ChipFrame
            The three chips, in order a, b, c.
        nfibers, npixels : int
            The common ``flux`` shape.

        Raises
        ------
        ValueError
            If :meth:`validate` fails, or a named array is missing or has
            a different shape from ``flux``.
        """

        self.validate()
        chips = list(self)
        shape = chips[0].flux.shape
        for chip in chips:
            for name in names:
                value = getattr(chip, name)
                if value is None or np.asarray(value).shape != shape:
                    raise ValueError(f"{name} must have the same shape as flux")
        return chips, shape[0], shape[1]

    @classmethod
    def from_mapping(cls, frame: Mapping[str, Any]) -> "VisitFrame":
        """Build a VisitFrame from a dict (the older frame form).

        Parameters
        ----------
        frame : Mapping
            With the chips under ``"chipa"``/``"a"`` etc., each a
            :class:`ChipFrame` or a dict of its fields, and optional
            ``"shift"`` and ``"tellstar"``.  Other keys go to ``metadata``.

        Returns
        -------
        frame : VisitFrame

        Raises
        ------
        KeyError
            If a chip is missing.
        """

        def convert(name: str) -> ChipFrame:
            """Convert chip ``name`` of the mapping to a :class:`ChipFrame`."""
            value = frame.get(f"chip{name}", frame.get(name))
            if isinstance(value, ChipFrame):
                return value
            if value is None:
                raise KeyError(f"chip{name}")
            kwargs = dict(value)
            if "error" in kwargs and "err" not in kwargs:
                kwargs["err"] = kwargs.pop("error")
            allowed = ChipFrame.__dataclass_fields__
            return ChipFrame(**{key: val for key, val in kwargs.items() if key in allowed})

        result = cls(*(convert(chip) for chip in CHIPS), shift=frame.get("shift", {}),
                     tellstar=frame.get("tellstar"))
        result.metadata.update({key: value for key, value in frame.items()
                                if key not in {"a", "b", "c", "chipa", "chipb", "chipc",
                                               "shift", "tellstar"}})
        return result
