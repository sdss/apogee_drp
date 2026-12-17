"""Writing the visit products: apCframe, apPlate and apVisit files.

The file layouts are declared in :mod:`apogee_drp.datamodel.layouts`
(``"Cframe"``, ``"Plate"``, ``"Visit"``) and written by
:func:`apogee_drp.datamodel.write_files`.  This module only builds what goes
into them: the units and bad-pixel conventions, the primary headers and the
tables (plugmap, plugmap header, telluric-star fits, dither shifts and
pairs) in the IDL ``mwrfits`` column conventions.

apCframe (IDL ``apvisit_outcframe.pro``; one file per chip): one calibrated
exposure, (300, 2048) per chip, in ADU: FLUX, ERROR, MASK, WAVELENGTH, SKY
FLUX, SKY ERROR, TELLURIC, TELLURIC ERROR, WAVE COEFFICIENTS, LSF
COEFFICIENTS, then the PLUGMAP, PLUGMAP HEADER, TELLURIC (telluric-star
fits) and SHIFT tables.

apPlate (IDL ``apvisit_output.pro``; one file per chip): the combined
spectra of all 300 fibers of a visit, HDUs 1-10 as apCframe in units of
1e-17 erg/s/cm^2/A, then PLUGMAP, PLUGMAP HEADER, SHIFT, PAIR and, if
available, FLUX CONVERSION.

apVisit (one file per star): the same arrays for one fiber, with the
three chips as rows (shape (3, 4096)), and a header with the star's ID,
coordinates, 2MASS magnitudes, S/N, VISITFLG and so on.

``BADERR`` (1e10) is the error given to bad pixels.
"""

from __future__ import annotations

import getpass
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ... import datamodel as dm
from ...datamodel.frame import ChipFrame, Frame
from ...datamodel.spectrum import StarSpectrum
from ...utils.bitmask import PixelBitMask, StarBitMask

BADERR = np.float32(1.0e10)
_OUTPUT_HISTORY = (
    "Output File:",
    " HDU0 - Header only",
    " HDU1 - Flux (ADU)",
    " HDU2 - Error (ADU)",
    " HDU3 - flag mask (bitwise OR combined)",
    "        1 - bad pixels",
    "        2 - cosmic ray",
    "        4 - saturated",
    "        8 - unfixable",
    " HDU4 - Wavelength (Ang)",
    " HDU5 - Sky (ADU)",
    " HDU6 - Sky Error (ADU)",
    " HDU7 - Telluric",
    " HDU8 - Telluric Error",
    " HDU9 - Wavelength coefficients",
    " HDU10 - LSF coefficients",
    " HDU11 - Plugmap structure",
    " HDU12 - Plugmap header",
    " HDU13 - Telluric structure",
    " HDU14 - Shift structure",
)


def _as_header(value: Any) -> fits.Header:
    """Return a copy of a FITS header, or build one from a mapping
    (COMMENT/HISTORY lists become cards).
    """
    if isinstance(value, fits.Header):
        return value.copy()
    if isinstance(value, Mapping):
        header = fits.Header()
        for key, item in value.items():
            if str(key).upper() in {"COMMENT", "HISTORY"}:
                for line in np.atleast_1d(item):
                    header[str(key).upper()] = str(line)
            elif item is not None:
                header[str(key).upper()] = item
        return header
    return fits.Header.fromstring(str(value), sep="\n")


def _clean_error(error: Any) -> np.ndarray:
    """Errors as float32 with non-finite, non-positive and BADERR values set to
    BADERR.
    """
    out = np.asarray(error, dtype=np.float32).copy()
    bad = ~np.isfinite(out) | (out <= 0) | (out == BADERR)
    out[bad] = BADERR
    return out


def _table_hdu(value: Any, name: str = "") -> fits.BinTableHDU:
    """Binary-table HDU named ``name`` from a table, structured array, mapping
    or HDU.
    """
    if isinstance(value, fits.BinTableHDU):
        hdu = value.copy()
        hdu.name = name
        return hdu
    if isinstance(value, Table):
        table = value
    elif isinstance(value, np.ndarray) and value.dtype.names:
        table = Table(value)
    elif isinstance(value, Mapping):
        columns = {}
        for key, item in value.items():
            array = np.asarray(item)
            columns[str(key)] = array.reshape((1,) + array.shape)
        table = Table(columns)
    elif hasattr(value, "__dataclass_fields__"):
        table = Table(
            {key: [getattr(value, key)] for key in value.__dataclass_fields__}
        )
    else:
        table = Table(rows=np.atleast_1d(value))
    return fits.BinTableHDU(table, name=name)


def idl_table(table: Table, nfiber: int = 300) -> Table:
    """Give a table the column layout IDL MWRFITS writes.

    Column names are upper case, one-element cells are scalars, 64-bit
    numbers become 32-bit (IDL long/float), and per-fiber 2-D cells stored
    [fiber, k] in Python are written [k, fiber] as IDL fltarr(nfiber, k) is.
    """
    out = Table()
    for name in table.colnames:
        col = np.asarray(table[name])
        cell = col.shape[1:]
        if cell and int(np.prod(cell)) == 1:
            col = col.reshape(len(col))
        elif len(cell) == 2 and cell[0] == nfiber and cell[1] != nfiber:
            col = np.swapaxes(col, 1, 2)
        elif str(name).upper() == "CHIPSHIFT" and cell == (3, 2):
            col = np.swapaxes(col, 1, 2)      # IDL fltarr(3,2)
        if col.dtype == np.int64:
            col = col.astype(np.int32)
        elif col.dtype == np.float64:
            col = col.astype(np.float32)
        out[str(name).upper()] = col
    return out


def _plugmap_metadata(plugmap: Any) -> dict[str, Any]:
    """The plugmap's scalar entries (no fiber/guide tables), with missing
    keywords filled as IDL does.
    """
    if not isinstance(plugmap, Mapping):
        values = vars(plugmap)
    else:
        values = plugmap
    output: dict[str, Any] = {}
    for key, value in values.items():
        if str(key).lower() in {"fiberdata", "guidedata"}:
            continue
        if value is None:
            # IDL fills a missing header keyword with SXPAR's 0, and the
            # PLUGMAP HEADER table then holds '0' (e.g. PROGRAMNAME on
            # all-sky configurations).  None cannot be written to FITS.
            value = "0"
        array = np.asarray(value)
        if array.ndim <= 1:
            output[str(key)] = array.reshape(1, -1) if array.ndim == 1 else [value]
    return output


def _idl_structure(value: Any) -> Table:
    """A table, dict or IDL-style structure as the table IDL ``mwrfits``
    writes (see :func:`idl_table`); an empty Table if it has no columns.

    The value goes through a FITS table first, as the writers always did,
    so the column types are exactly those of earlier products (columns
    read back from FITS are big-endian, which :func:`idl_table` leaves
    as they are).
    """
    if value is None:
        return Table()
    if isinstance(value, (list, tuple)) and value and \
            hasattr(value[0], "__dataclass_fields__"):
        names = list(value[0].__dataclass_fields__)
        value = Table({key: [np.asarray(getattr(item, key)) for item in value]
                       for key in names})
    hdu = _table_hdu(value)
    if not len(hdu.columns):
        return Table()
    return idl_table(Table(hdu.data))


def plugmap_table(fiberdata: Any) -> Table:
    """The PLUGMAP table: the fiber table with upper-case column names, as
    IDL MWRFITS writes it.

    Other DRP code (e.g. apogeedrp.check_apred) reads OBJTYPE, FIBERID and so
    on from apPlate/apCframe HDU 11 by these names.
    """
    table = fiberdata if isinstance(fiberdata, Table) else _table_from(fiberdata)
    out = Table()
    for name in table.colnames:
        out[str(name).upper()] = table[name]
    return out


def _table_from(value: Any) -> Table:
    """A Table from a structured array, mapping or HDU (see :func:`_table_hdu`)."""
    return Table(_table_hdu(value).data)


def write_cframes(
    frame: Any,
    plugmap: Any,
    outfiles: Sequence[str | Path],
    *,
    overwrite: bool = True,
    pipeline_version: str | None = None,
) -> list[str]:
    """Write one calibrated exposure as three apCframe files (one per chip).

    The layout is ``"Cframe"`` in :mod:`apogee_drp.datamodel.layouts`
    (see the module docstring).  The primary header is the chip's header
    plus history cards (time, user, host, Python and pipeline versions,
    HDU list).  Errors that are nonfinite or <= 0 are
    written as ``BADERR``.  Tables are written as IDL ``mwrfits`` does
    (upper-case names, 32-bit numbers; see :func:`idl_table`).

    Parameters
    ----------
    frame : Frame or dict
        The exposure: three chips with flux, err, mask, wavelength, sky,
        skyerr, telluric, telluricerr, wcoef, lsfcoef and header, plus
        ``tellstar`` and ``shift``.
    plugmap : dict or object
        Plugmap with ``fiberdata`` and its metadata.
    outfiles : sequence of str or Path
        The three file names, chips a, b, c (from ``ApLoad.filename(
        "Cframe", ...)``).
    overwrite : bool, optional, keyword-only
        Overwrite existing files.  Default True.
    pipeline_version : str, optional, keyword-only
        Written to the history.

    Returns
    -------
    written : list of str
        The files written.

    Raises
    ------
    ValueError
        If ``outfiles`` does not have 3 names.
    KeyError or AttributeError
        If a chip lacks a required array.
    """

    if len(outfiles) != 3:
        raise ValueError("outfiles must contain exactly three chip filenames")
    tables = {
        "plugmap": plugmap_table(plugmap["fiberdata"]),
        "plugmap_header": _idl_structure(_plugmap_metadata(plugmap)),
        "tellstar": _idl_structure(frame.tellstar),
        "shift": _idl_structure(frame.shift),
    }
    chips = []
    for index in range(3):
        chip = frame.chip(index)
        header = _as_header(chip.header)
        lead = "AP1DVISIT: "
        header.add_history(
            lead + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        header.add_history(lead + f"{getpass.getuser()} on {platform.node()}")
        header.add_history(lead + f"Python {platform.python_version()}")
        if pipeline_version:
            header.add_history(
                lead + " APOGEE Reduction Pipeline Version: " + pipeline_version
            )
        for line in _OUTPUT_HISTORY:
            header.add_history(lead + line)
        chips.append(ChipFrame(
            flux=chip.flux, err=_clean_error(chip.err), mask=chip.mask,
            header=header, wavelength=chip.wavelength, sky=chip.sky,
            skyerr=chip.skyerr, telluric=chip.telluric,
            telluricerr=chip.telluricerr, wcoef=chip.wcoef,
            lsfcoef=chip.lsfcoef, extra=dict(tables)))
    return dm.write_files(Frame(*chips), "Cframe", [str(f) for f in outfiles],
                          overwrite=overwrite)


FLUX_SCALE = 1.0e-17
BADMASK = 16639
PIXEL_BITS = PixelBitMask()
STAR_BITS = StarBitMask()


@dataclass
class VisitProductResult:
    """What :func:`write_visit_products` wrote.

    Attributes
    ----------
    plate_files : list of str
        The apPlate files (empty for ``single``).
    visit_files : list of str
        The apVisit files.
    skipped_fibers : list of int
        Fiber IDs with no APOGEE plugmap entry.
    """
    plate_files: list[str]
    visit_files: list[str]
    skipped_fibers: list[int]


def _optional_column(fiberdata: Any, name: str) -> Any:
    """Column ``name`` of the fiber table (dict, Table or structured array),
    or None if it has no such column.
    """
    if isinstance(fiberdata, Mapping):
        names = fiberdata.keys()
    else:
        names = getattr(fiberdata, "colnames", None) or fiberdata.dtype.names or ()
    return fiberdata[name] if name in names else None


def _column(fiberdata: Any, name: str, default: Any = None) -> np.ndarray:
    """Return a required plugmap column as an array; raise if it is missing."""
    value = _optional_column(fiberdata, name)
    if value is None:
        value = default
    if value is None:
        raise ValueError(f"required plugmap column {name!r} is missing")
    return np.asarray(value)


def _validate_frame(frame: Frame) -> tuple[list[ChipFrame], int, int]:
    """Check that ``frame`` has everything the apPlate/apVisit writers need.

    Parameters
    ----------
    frame : Frame

    Returns
    -------
    chips : list of ChipFrame
    nfibers, npixels : int

    Raises
    ------
    ValueError
        If a sky or telluric array is missing or has the wrong shape, or
        the wavelength or LSF coefficients are missing.
    """
    chips, nfibers, npixels = frame.require(
        "wavelength", "sky", "skyerr", "telluric", "telluricerr")
    if any(chip.lsfcoef is None or chip.wcoef is None for chip in chips):
        raise ValueError("lsfcoef and wcoef are required")
    return chips, nfibers, npixels


def _error_array(values: Any) -> np.ndarray:
    """Errors scaled to the product flux units; bad values become BADERR."""
    values = np.asarray(values, dtype=np.float32)
    bad = (values == BADERR) | ~np.isfinite(values)
    output = values / np.float32(FLUX_SCALE)
    output[bad] = BADERR
    return output


def _flux_array(values: Any) -> tuple[np.ndarray, np.ndarray]:
    """Flux scaled to the product units; returns (flux, bad) with non-finite
    values set to 0.
    """
    output = np.asarray(values, dtype=np.float32) / np.float32(FLUX_SCALE)
    bad = ~np.isfinite(output)
    output[bad] = 0.0
    return output, bad


def _primary_header(
    source: Any,
    *,
    plate: Any,
    mjd: int,
    locid: Any,
    telescope: str,
    reduction_version: str,
    software_version: str,
) -> fits.Header:
    """Primary header of the plate products: the frame header without AP2D/AP3D
    history, plus plate, MJD, location, telescope and version cards.
    """
    header = _as_header(source)
    # IDL removes inherited AP2D/AP3D history from the plate products.
    retained = []
    for card in header.cards:
        if card.keyword == "HISTORY" and (
            str(card.value).startswith("AP2D:")
            or str(card.value).startswith("AP3D:")
        ):
            continue
        retained.append(card)
    header = fits.Header(retained)
    header["V_APRED"] = software_version
    header["APRED"] = reduction_version
    header["PLATE"] = plate
    header["MJD5"] = int(mjd)
    try:
        header["LOCID"] = int(str(locid).strip())
    except (TypeError, ValueError):
        header["LOCID"] = locid
    header["DATE"] = (__import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"),
                      "Creation UTC (CCCC-MM-DD) date of FITS header")
    header["TELESCOP"] = telescope
    header.add_history("AP1DVISIT: Python output")
    return header


def write_plate_products(
    frame: Frame,
    plugmap: Any,
    shiftstr: Any,
    pairstr: Any,
    files: Sequence[str | Path],
    *,
    telescope: str = "apo25m",
    reduction_version: str = "",
    software_version: str = "",
    overwrite: bool = True,
) -> list[str]:
    """Write the combined visit spectra of all fibers as three apPlate files.

    The HDU layout is in the module docstring.  Flux and error are kept
    in the units of ``frame`` (approximately erg/s/cm^2/A after
    :func:`~.flux.flux_calibrate`).

    Parameters
    ----------
    frame : Frame
        Combined, flux-calibrated visit, (300, 4096) per chip when
        dithered.  ``metadata["fluxcorr"]``, if present, is written as
        FLUX CONVERSION.
    plugmap : dict or object
        Plugmap with ``fiberdata``.
    shiftstr : sequence of ShiftRecord or table
        Dither shifts of the exposures (SHIFT HDU).
    pairstr : sequence of DitherPair or table, or None
        The dither pairs (PAIR HDU).
    files : sequence of str or Path
        apPlate file names for chips a, b, c.
    telescope : str, optional, keyword-only
        Telescope written to the header.  Default ``"apo25m"``.
    reduction_version : str, optional, keyword-only
        Reduction version (APRED card).
    software_version : str, optional, keyword-only
        Pipeline version (V_APRED card).
    overwrite : bool, optional, keyword-only
        Overwrite existing files.  Default True.

    Returns
    -------
    written : list of str
        The files written.
    """

    if len(files) != 3:
        raise ValueError("files must contain one apPlate filename per chip")
    chips, _, _ = _validate_frame(frame)
    plate = plugmap.get("plateid", plugmap.get("plate"))
    mjd = int(plugmap["mjd"])
    locid = plugmap.get("locationid", -1)
    fiberdata = plugmap["fiberdata"]
    fluxcorr = frame.metadata.get("fluxcorr")
    tables = {
        "plugmap": plugmap_table(fiberdata),
        "plugmap_header": _idl_structure(_plugmap_metadata(plugmap)),
        "shift": _idl_structure(shiftstr),
        "pair": _idl_structure(pairstr),
    }
    if fluxcorr is not None:
        # Per-fiber ADU-to-flux factors from the flux calibration (FLUXFLAM
        # source).
        tables["fluxcorr"] = np.asarray(fluxcorr, dtype=np.float32)
    plate_chips = []
    for chip in chips:
        primary = _primary_header(
            chip.header,
            plate=plate,
            mjd=mjd,
            locid=locid,
            telescope=telescope,
            reduction_version=reduction_version,
            software_version=software_version,
        )
        # Fluxes in 1e-17 erg/s/cm^2/A; non-finite pixels become 0 and get
        # BADPIX.
        flux, nonfinite = _flux_array(chip.flux)
        mask = np.asarray(chip.mask, dtype=np.int16).copy()
        mask[nonfinite] |= np.int16(PIXEL_BITS.getval("BADPIX"))
        plate_chips.append(ChipFrame(
            flux=flux, err=_error_array(chip.err), mask=mask, header=primary,
            wavelength=chip.wavelength,
            sky=np.asarray(chip.sky, dtype=np.float32) / np.float32(FLUX_SCALE),
            skyerr=_error_array(chip.skyerr), telluric=chip.telluric,
            telluricerr=chip.telluricerr, wcoef=chip.wcoef,
            lsfcoef=chip.lsfcoef, extra=dict(tables)))
    return dm.write_files(Frame(*plate_chips), "Plate", [str(f) for f in files],
                          overwrite=overwrite)


def _header_value(value: Any) -> Any:
    """IDL SXADDPAR writes non-finite floats as the strings NaN/Infinity;
    astropy refuses them as numbers."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        if np.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _fiber_value(fiberdata: Any, name: str, index: int, default: Any = None) -> Any:
    """Value of a plugmap column for one fiber, as a Python scalar, or
    ``default``.
    """
    values = _optional_column(fiberdata, name)
    if values is None:
        return default
    value = np.asarray(values)[index]
    return value.item() if np.ndim(value) == 0 and hasattr(value, "item") else value


def _magnitude(fiberdata: Any, index: int, band: int) -> float:
    """J, H or K (band 0, 1, 2) magnitude of one fiber, from JMAG/HMAG/KMAG or
    the MAG array.
    """
    direct = ("jmag", "hmag", "kmag")[band]
    value = _fiber_value(fiberdata, direct, index)
    if value is not None:
        return float(value)
    magnitudes = np.asarray(_optional_column(fiberdata, "mag"))
    return float(magnitudes[index, band])


def _neighbor_delta(
    fiberdata: Any,
    spectrograph: np.ndarray,
    fiberids: np.ndarray,
    index: int,
    neighbor_id: int,
) -> float:
    """H-magnitude difference to the neighbouring fiber ``neighbor_id`` (99.99
    if absent or unmeasured), used for the bright-neighbour flags.
    """
    found = np.flatnonzero((spectrograph == 2) & (fiberids == neighbor_id))
    if found.size == 0:
        return 99.99
    neighbor_h = _magnitude(fiberdata, int(found[0]), 1)
    return 99.99 if neighbor_h < 0.01 else neighbor_h - _magnitude(fiberdata, index, 1)


def _visit_flag(
    flux: np.ndarray,
    error: np.ndarray,
    mask: np.ndarray,
    *,
    mjd: int,
    hplus: float,
    hminus: float,
    mtpflux: float | None,
) -> tuple[int, float, np.ndarray]:
    """STARFLAG bits, S/N and per-pixel mask summary of one apVisit spectrum,
    as IDL AP1DVISIT.
    """
    middle_good = (
        (flux[1] > 0)
        & (error[1] > 0)
        & ((mask[1].astype(np.int64) & BADMASK) == 0)
    )
    snr = (
        float(np.median(flux[1, middle_good] / error[1, middle_good]))
        if np.any(middle_good)
        else 0.0
    )
    flag = 0
    if snr < 5:
        flag |= int(STAR_BITS.getval("LOW_SNR"))
    if mjd <= 55761:
        flag |= int(STAR_BITS.getval("COMMISSIONING"))
    if min(hplus, hminus) < -5:
        flag |= int(STAR_BITS.getval("VERY_BRIGHT_NEIGHBOR"))
    elif min(hplus, hminus) < -2.5:
        flag |= int(STAR_BITS.getval("BRIGHT_NEIGHBOR"))
    if mtpflux is not None:
        if mtpflux < 0.75:
            flag |= int(STAR_BITS.getval("MTPFLUX_LT_75"))
        if mtpflux < 0.5:
            flag |= int(STAR_BITS.getval("MTPFLUX_LT_50"))

    persistence = (
        ("PERSIST_HIGH", "PERSIST_HIGH"),
        ("PERSIST_MED", "PERSIST_MED"),
        ("PERSIST_LOW", "PERSIST_LOW"),
    )
    cumulative = np.zeros(mask.shape, dtype=bool)
    for pixel_name, star_name in persistence:
        cumulative |= (
            mask.astype(np.int64) & int(PIXEL_BITS.getval(pixel_name))
        ) > 0
        if np.count_nonzero(cumulative) / mask.size > 0.2:
            flag |= int(STAR_BITS.getval(star_name))
            break

    blue_median = np.median(flux[2])
    green_median = np.median(flux[1])
    expected_ratio = (1.55 / 1.62) ** -4
    if blue_median > 1.5 * green_median * expected_ratio:
        flag |= int(STAR_BITS.getval("PERSIST_JUMP_POS"))
    if blue_median < 0.667 * green_median * expected_ratio:
        flag |= int(STAR_BITS.getval("PERSIST_JUMP_NEG"))
    # Visits with evident persistence: mark all persistence pixels BADPIX.
    # Intentionally differs from IDL apvisit_output.pro, where operator
    # precedence ("mask and maskval(...) gt 0" is "mask and 1") makes this
    # step select only pixels that are already BADPIX, so IDL never adds it.
    if flag & int(STAR_BITS.getval("PERSIST_JUMP_POS")):
        persistence_pixels = np.zeros(mask.shape, dtype=bool)
        for name in ("PERSIST_LOW", "PERSIST_MED", "PERSIST_HIGH"):
            persistence_pixels |= (
                mask.astype(np.int64) & int(PIXEL_BITS.getval(name))
            ) > 0
        mask[persistence_pixels] |= np.int16(PIXEL_BITS.getval("BADPIX"))
    mask[~np.isfinite(flux)] |= np.int16(PIXEL_BITS.getval("BADPIX"))
    if np.count_nonzero(mask.astype(np.int64) & BADMASK) / mask.size > 0.2:
        flag |= int(STAR_BITS.getval("BAD_PIXELS"))
    return flag, snr, mask


def _relative_fluxes(relflux: Any | None, nfibers: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Relative fluxes and their per-MTP-block medians (30-fiber blocks, IDL
    upper median), or None.
    """
    if relflux is None:
        return None
    relative = np.asarray(relflux, dtype=np.float64).copy()
    if relative.shape != (nfibers,):
        raise ValueError("relflux must contain one value per detector fiber")
    mtp = relative.copy()
    for start in range(0, nfibers, 30):
        # IDL median() of an even-sized sample returns the upper middle value
        block = np.sort(relative[start : start + 30])
        mtp[start : start + 30] = block[block.size // 2]
    relative /= np.max(relative)
    mtp /= np.max(mtp)
    return relative, mtp


def build_visit_spectrum(
    frame: Frame,
    plugmap: Any,
    fiber_row: int,
    *,
    survey: str | None = None,
    relflux: Any | None = None,
    telescope: str = "apo25m",
    reduction_version: str = "",
    software_version: str = "",
) -> StarSpectrum:
    """Make the apVisit spectrum of one fiber (write it with
    ``datamodel.write_files(spectrum, "Visit", filename)``).

    The arrays of the fiber on the three chips are stacked into (3, npix)
    images; flux, error and sky are divided by 1e-17 (units of 1e-17
    erg/s/cm^2/A).  The header has the target information from the
    plugmap (OBJID, RA, DEC, J/H/KMAG, OBJTYPE), PLATE, MJD5, FIBERID,
    TELESCOP, SNR (median S/N), HPLUS/HMINUS (H magnitude of fiber +1 / -1
    minus this star's, 99.99 if none; for the bright-neighbor flags), RELFLUX/MTPFLUX, VISITFLG
    (STARFLAG bits for bright neighbors, low S/N, etc.), FLUXFLAM,
    SURVEY, APRED and V_APRED.

    Parameters
    ----------
    frame : Frame
        Combined, flux-calibrated visit.
    plugmap : dict or object
        Plugmap with ``fiberdata`` and ``plateid``/``mjd``.
    fiber_row : int
        Detector row of the fiber (fiber ID = 300 - row).
    survey : str, optional, keyword-only
        SURVEY card.
    relflux : array-like, optional, keyword-only
        Relative fiber throughputs from the apFlux file, for RELFLUX and
        MTPFLUX.
    telescope : str, optional, keyword-only
        Telescope written to the header.  Default ``"apo25m"``.
    reduction_version : str, optional, keyword-only
        Reduction version (APRED card).
    software_version : str, optional, keyword-only
        Pipeline version (V_APRED card).

    Returns
    -------
    spectrum : StarSpectrum
        Arrays (3, npix), chips a, b, c, coefficients (3, ncoef), the
        primary header, and ``extra["fluxcorr"]`` (FLUX CONVERSION) when
        the flux calibration has per-chip factors.
    """

    chips, nfibers, _ = _validate_frame(frame)
    if not 0 <= fiber_row < nfibers:
        raise IndexError("fiber_row is outside the frame")
    fiberdata = plugmap["fiberdata"]
    fiberids = _column(fiberdata, "fiberid").astype(int)
    spectrograph = _column(fiberdata, "spectrographid").astype(int)
    # Detector row r holds fiber 300 - r; find that fiber's plugmap row.
    fiber_id = 300 - fiber_row
    match = np.flatnonzero((spectrograph == 2) & (fiberids == fiber_id))
    if match.size == 0:
        raise ValueError(f"fiber {fiber_id} has no spectrograph-2 plugmap row")
    index = int(match[0])
    plate = plugmap.get("plateid", plugmap.get("plate"))
    mjd = int(plugmap["mjd"])
    locid = plugmap.get("locationid", -1)
    # H-magnitude contrast with the neighbouring fibers (bright-neighbour
    # flags).
    hplus = _neighbor_delta(fiberdata, spectrograph, fiberids, index, fiber_id + 1)
    hminus = _neighbor_delta(fiberdata, spectrograph, fiberids, index, fiber_id - 1)
    relative = _relative_fluxes(relflux, nfibers)
    this_mtp = None if relative is None else float(relative[1][fiber_row])

    # This fiber's spectrum, chip by chip ([chip, pixel]).
    raw_flux = np.stack(
        [chip.flux[fiber_row] for chip in chips]
    ).astype(np.float32)
    raw_error = np.stack(
        [chip.err[fiber_row] for chip in chips]
    ).astype(np.float32)
    mask = np.stack(
        [chip.mask[fiber_row] for chip in chips]
    ).astype(np.int16)
    # STARFLAG bits, S/N and summary mask, as AP1DVISIT computes them.
    visit_flag, snr, mask = _visit_flag(
        raw_flux.copy(),
        raw_error,
        mask,
        mjd=mjd,
        hplus=hplus,
        hminus=hminus,
        mtpflux=this_mtp,
    )

    # Primary header: exposure cards from the plate frame, then target and
    # survey cards from the plugmap.
    source_header = _as_header(chips[0].header)
    header = fits.Header()
    for key in ("DATE-OBS", "EXPTIME", "JD-MID", "UT-MID", "NPAIRS"):
        if key in source_header:
            header[key] = source_header[key]
    ncombine = int(source_header.get("NCOMBINE", 1))
    header["NCOMBINE"] = ncombine
    for number in range(1, ncombine + 1):
        key = f"FRAME{number}"
        if key in source_header:
            header[key] = source_header[key]
    try:
        header["LOCID"] = int(str(locid).strip())
    except (TypeError, ValueError):
        header["LOCID"] = locid
    header["DATE"] = (__import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"),
                      "Creation UTC (CCCC-MM-DD) date of FITS header")
    header["PLATE"] = plate
    header["TELESCOP"] = telescope
    header["MJD5"] = mjd
    header["FIBERID"] = fiber_id
    header["OBJID"] = str(_fiber_value(fiberdata, "tmass_style", index, "")).strip()
    header["OBJTYPE"] = str(_fiber_value(fiberdata, "objtype", index, "")).strip()
    header["RA"] = float(_fiber_value(fiberdata, "ra", index, np.nan))
    header["DEC"] = float(_fiber_value(fiberdata, "dec", index, np.nan))
    header["JMAG"] = _magnitude(fiberdata, index, 0)
    header["HMAG"] = _magnitude(fiberdata, index, 1)
    header["KMAG"] = _magnitude(fiberdata, index, 2)
    header["SNR"] = snr
    if survey is not None:
        header["SURVEY"] = str(survey).strip()
    for output_key, source_key in (
        ("TARG1", "target1"),
        ("TARG2", "target2"),
        ("TARG3", "target3"),
        ("TARG4", "target4"),
        ("SVAPTRG0", "sdssv_apogee_target0"),
        ("CATID", "catalogid"),
        ("SDSSID", "sdss_id"),
        ("GRELEASE", "gaia_release"),
        ("GSRCID", "gaia_sourceid"),
        ("GPLX", "gaia_plx"),
        ("GPMRA", "gaia_pmra"),
        ("GPMDEC", "gaia_pmdec"),
        ("GGMAG", "gaia_gmag"),
        ("GBPMAG", "gaia_bpmag"),
        ("GRPMAG", "gaia_rpmag"),
    ):
        value = _fiber_value(fiberdata, source_key, index)
        if value is not None:
            header[output_key] = _header_value(value)
    header["HPLUS"] = hplus
    header["HMINUS"] = hminus
    # FPS-era (MJD >= 59556) targeting cards.
    if mjd >= 59556:
        for output_key, source_key in (
            ("ASSIGNED", "assigned"),
            ("ONTARGET", "on_target"),
            ("VALID", "valid"),
            ("SVTARG0", "sdssv_apogee_target0"),
            ("CARTON1", "firstcarton"),
            ("CADENCE", "cadence"),
            ("PROGRAM", "program"),
            ("CATEGORY", "category"),
        ):
            value = _fiber_value(fiberdata, source_key, index)
            if value is not None:
                header[output_key] = _header_value(value)
    if relative is not None:
        header["RELFLUX"] = float(relative[0][fiber_row])
        header["MTPFLUX"] = float(relative[1][fiber_row])
    header["VISITFLG"] = visit_flag
    # FLUXFLAM: ADU-to-flux conversion of this fiber.
    fluxcorr = frame.metadata.get("fluxcorr")
    if fluxcorr is not None:
        array = np.asarray(fluxcorr)
        header["FLUXFLAM"] = (
            float(array[fiber_row])
            if array.ndim == 1
            else float(np.median(array[..., fiber_row]))
        )
    header["V_APRED"] = software_version
    header["APRED"] = reduction_version
    header.add_history("AP1DVISIT: Python individual visit product")

    # Arrays [chip, pixel], in the apVisit units.
    flux, _ = _flux_array(raw_flux)

    def stack(name):
        return np.stack([getattr(chip, name)[fiber_row] for chip in chips])

    spectrum = StarSpectrum(
        flux=flux,
        err=_error_array(raw_error),
        mask=mask,
        wavelength=stack("wavelength"),
        sky=stack("sky") / np.float32(FLUX_SCALE),
        skyerr=stack("skyerr") / np.float32(FLUX_SCALE),
        telluric=stack("telluric"),
        telluricerr=stack("telluricerr"),
        wcoef=stack("wcoef"),
        lsfcoef=stack("lsfcoef"),
        header=header,
    )
    if fluxcorr is not None and np.asarray(fluxcorr).ndim > 1:
        spectrum.extra["fluxcorr"] = np.asarray(fluxcorr)[..., fiber_row]
    return spectrum


def write_visit_products(
    frame: Frame,
    plugmap: Any,
    shiftstr: Any,
    pairstr: Any,
    *,
    plate_files: Sequence[str | Path] | None = None,
    visit_directory: str | Path,
    visit_filename: Callable[[int, str], str] | None = None,
    single: bool = False,
    mjdfrac: float | None = None,
    survey: str | None = None,
    relflux: Any | None = None,
    telescope: str = "apo25m",
    reduction_version: str = "",
    software_version: str = "",
    overwrite: bool = True,
) -> VisitProductResult:
    """Write the apPlate files and one apVisit file per star of a visit.

    apVisit files are written for fibers on the APOGEE spectrograph with
    holetype OBJECT, objtype STAR or HOT_STD and a real 2MASS-style ID.

    Parameters
    ----------
    frame : Frame
        Combined, flux-calibrated visit.
    plugmap : dict or object
        Plugmap with ``fiberdata``, ``mjd`` and ``plateid``.
    shiftstr : sequence of ShiftRecord or table
        Dither shifts (apPlate SHIFT HDU).
    pairstr : sequence of DitherPair or table, or None
        Dither pairs (apPlate PAIR HDU).
    plate_files : sequence of str or Path, optional, keyword-only
        apPlate file names for chips a, b, c.  Required unless ``single``.
    visit_directory : str or Path, keyword-only
        Directory for the apVisit files (created if needed).
    visit_filename : callable, optional, keyword-only
        ``visit_filename(fiber_id, object_id) -> file name``.  Default:
        ``apVisit-<plate>-<mjd>-<fiber>.fits`` (the production backend
        passes the ``ApLoad`` name,
        ``apVisit-<apred>-<telescope>-<plate>-<mjd>-<fiber>.fits``).
    single : bool, optional, keyword-only
        1-m single-object data: no apPlate files, telescope apo1m.
        Default False.
    mjdfrac : float, optional, keyword-only
        Fractional MJD for the default apVisit name (1-m data).
    survey : str, optional, keyword-only
        SURVEY card.
    relflux : array-like, optional, keyword-only
        Relative fiber throughputs (RELFLUX and MTPFLUX cards).
    telescope : str, optional, keyword-only
        Telescope written to the header.  Default ``"apo25m"``.
    reduction_version : str, optional, keyword-only
        Reduction version (APRED card).
    software_version : str, optional, keyword-only
        Pipeline version (V_APRED card).
    overwrite : bool, optional, keyword-only
        Overwrite existing files.  Default True.

    Returns
    -------
    result : VisitProductResult

    Raises
    ------
    ValueError
        If ``plate_files`` is missing and not ``single``.
    """

    _, nfibers, _ = _validate_frame(frame)
    plate_written: list[str] = []
    if not single:
        if plate_files is None:
            raise ValueError("plate_files are required unless single=True")
        plate_written = write_plate_products(
            frame,
            plugmap,
            shiftstr,
            pairstr,
            plate_files,
            telescope=telescope,
            reduction_version=reduction_version,
            software_version=software_version,
            overwrite=overwrite,
        )
    fiberdata = plugmap["fiberdata"]
    fiberids = _column(fiberdata, "fiberid").astype(int)
    spectrograph = _column(fiberdata, "spectrographid").astype(int)
    holetype = np.char.upper(_column(fiberdata, "holetype").astype(str))
    objtype = np.char.upper(_column(fiberdata, "objtype").astype(str))
    object_id = _column(fiberdata, "tmass_style").astype(str)
    directory = Path(visit_directory)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    skipped: list[int] = []
    plate = plugmap.get("plateid", plugmap.get("plate"))
    mjd = int(plugmap["mjd"])

    for fiber_row in range(nfibers):
        fiber_id = 300 - fiber_row
        match = np.flatnonzero((spectrograph == 2) & (fiberids == fiber_id))
        if match.size == 0:
            skipped.append(fiber_id)
            continue
        index = int(match[0])
        eligible = (
            holetype[index] == "OBJECT"
            and objtype[index] in {"STAR", "HOT_STD"}
            and object_id[index] not in {"-", "2MNone"}
        )
        if not eligible:
            continue
        if visit_filename is None:
            mjd_text = f"{mjdfrac:.2f}" if mjdfrac is not None else str(mjd)
            filename = f"apVisit-{plate}-{mjd_text}-{fiber_id:03d}.fits"
        else:
            filename = visit_filename(fiber_id, object_id[index].strip())
        output = directory / filename
        spectrum = build_visit_spectrum(
            frame,
            plugmap,
            fiber_row,
            survey=survey,
            relflux=relflux,
            telescope="apo1m" if single else telescope,
            reduction_version=reduction_version,
            software_version=software_version,
        )
        written.extend(dm.write_files(spectrum, "Visit", str(output),
                                      overwrite=overwrite))
    return VisitProductResult(plate_written, written, skipped)
