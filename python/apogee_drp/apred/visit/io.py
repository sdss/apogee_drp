"""Reading and writing apCframe files (IDL ``apvisit_outcframe.pro``).

An apCframe file is one calibrated exposure on one chip.  Arrays are
(nfiber, npix) in Python, i.e. NAXIS1 = pixel and NAXIS2 = fiber in the
file, as the IDL product.  HDUs:

====  ==================  =========================================
HDU   EXTNAME             Content
====  ==================  =========================================
0                         Header only (history lists the HDUs)
1     FLUX                Flux (ADU), float32, (300, 2048)
2     ERROR               Error (ADU), float32
3     MASK                PIXMASK, int16
4     WAVELENGTH          Wavelength (A), float64
5     SKY FLUX            Sky subtracted (ADU)
6     SKY ERROR           Its error
7     TELLURIC            Telluric absorption divided out
8     TELLURIC ERROR      Its error
9     WAVE COEFFICIENTS   Wavelength coefficients, (300, 14)
10    LSF COEFFICIENTS    LSF coefficients
11    PLUGMAP             Fiber table, upper-case columns
12    PLUGMAP HEADER      Plugmap metadata
13    TELLURIC            Telluric-star fit table
14    SHIFT               Dither-shift table
====  ==================  =========================================

``BADERR`` (1e10) is the error given to bad pixels.
"""

from __future__ import annotations

import copy
import getpass
import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ...utils import records

from .models import ChipFrame, VisitFrame

BADERR = np.float32(1.0e10)

IMAGE_EXTENSIONS = (
    ("flux", np.float32, "FLUX", "Flux (ADU)"),
    ("err", np.float32, "ERROR", "Flux Error (ADU)"),
    ("mask", np.int16, "MASK", "Flag Mask (bitwise)"),
    ("wavelength", np.float64, "WAVELENGTH", "Wavelength (Ang)"),
    ("sky", np.float32, "SKY FLUX", "Sky (ADU)"),
    ("skyerr", np.float32, "SKY ERROR", "Sky Error (ADU)"),
    ("telluric", np.float32, "TELLURIC", "Telluric"),
    ("telluricerr", np.float32, "TELLURIC ERROR", "Telluric Error"),
    (
        "wcoef",
        np.float64,
        "WAVE COEFFICIENTS",
        "Wavelength Coefficients",
    ),
    ("lsfcoef", np.float64, "LSF COEFFICIENTS", "LSF Coefficients"),
)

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


def _image_hdu(
    data: Any,
    *,
    dtype: Any,
    extname: str,
    bunit: str,
) -> fits.ImageHDU:
    """apCframe image HDU with the IDL header cards and history lines.

    Coefficient arrays are transposed to the IDL [coefficient, fiber]
    layout.
    """
    array = np.asarray(data, dtype=dtype)
    if extname in ("WAVE COEFFICIENTS", "LSF COEFFICIENTS") and array.ndim == 2:
        # In memory [fiber, coefficient]; the IDL file layout is
        # [coefficient, fiber] in numpy order (NAXIS1 = nfiber).
        nfiber = 300
        if array.shape[0] == nfiber and array.shape[1] != nfiber:
            array = array.T
    hdu = fits.ImageHDU(array, name=extname)
    hdu.header["CTYPE1"] = "Pixel"
    hdu.header["CTYPE2"] = "Fiber"
    hdu.header["BUNIT"] = bunit
    if extname == "MASK":
        hdu.header.add_history("Explanation of BITWISE flag mask (OR combined)")
        for line in (
            " 1 - bad pixels",
            " 2 - cosmic ray",
            " 4 - saturated",
            " 8 - unfixable",
        ):
            hdu.header.add_history(line)
    elif extname == "WAVE COEFFICIENTS":
        for line in (
            "Wavelength Coefficients to be used with PIX2WAVE.PRO:",
            " 1 Global additive pixel offset",
            " 4 Sine Parameters",
            " 7 Polynomial parameters",
        ):
            hdu.header.add_history(line)
    elif extname == "LSF COEFFICIENTS":
        hdu.header.add_history(
            "LSF Coefficients to be used with LSF_GH.PRO"
        )
    return hdu


def _table_hdu(value: Any, name: str) -> fits.BinTableHDU:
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


def plugmap_hdu(fiberdata: Any) -> fits.BinTableHDU:
    """PLUGMAP extension with upper-case column names, as IDL MWRFITS writes.

    Other DRP code (e.g. apogeedrp.check_apred) reads OBJTYPE, FIBERID and so
    on from apPlate/apCframe HDU 11 by these names.
    """
    hdu = _table_hdu(fiberdata, "PLUGMAP")
    for name in list(hdu.columns.names):
        if name != name.upper():
            hdu.columns.change_name(name, name.upper())
    return hdu


def _lower_columns(table: Table) -> Table:
    """Python visit code uses lower-case plugmap column names."""
    for name in table.colnames:
        if name != name.lower():
            table.rename_column(name, name.lower())
    return table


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


def write_cframes(
    frame: Any,
    plugmap: Any,
    outfiles: Sequence[str | Path],
    *,
    overwrite: bool = True,
    pipeline_version: str | None = None,
) -> list[str]:
    """Write one calibrated exposure as three apCframe files (one per chip).

    The layout is in the module docstring.  The primary header is the
    chip's header plus history cards (time, user, host, Python and
    pipeline versions, HDU list).  Errors that are nonfinite or <= 0 are
    written as ``BADERR``.  Tables are written as IDL ``mwrfits`` does
    (upper-case names, 32-bit numbers; see :func:`idl_table`).

    Parameters
    ----------
    frame : VisitFrame or dict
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
    tellstar = records.get_field(frame, "tellstar")
    shift = records.get_field(frame, "shift")
    fiberdata = records.get_field(plugmap, "fiberdata")
    plugmeta = _plugmap_metadata(plugmap)
    written: list[str] = []

    for index, filename in enumerate(outfiles):
        chip = records.chip(frame, index)
        for field, *_ in IMAGE_EXTENSIONS:
            records.get_field(chip, field)

        header = _as_header(records.get_field(chip, "header"))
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

        hdus: list[fits.hdu.base.ExtensionHDU] = [fits.PrimaryHDU(header=header)]
        for field, dtype, extname, bunit in IMAGE_EXTENSIONS:
            data = records.get_field(chip, field)
            if field == "err":
                data = _clean_error(data)
            hdus.append(
                _image_hdu(data, dtype=dtype, extname=extname, bunit=bunit)
            )
        hdus.append(plugmap_hdu(fiberdata))
        for value, extname in ((plugmeta, "PLUGMAP HEADER"),
                               (tellstar, "TELLURIC"), (shift, "SHIFT")):
            hdu = _table_hdu(value, extname)
            if len(hdu.columns):
                hdu = fits.BinTableHDU(idl_table(Table(hdu.data)), name=extname)
            hdus.append(hdu)

        path = str(filename)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList(hdus).writeto(
            path, overwrite=overwrite, output_verify="silentfix"
        )
        written.append(path)
    return written


def read_cframes(files: Sequence[str | Path]) -> VisitFrame:
    """Read the three apCframe files of an exposure.

    Parameters
    ----------
    files : sequence of str or Path
        apCframe files of chips a, b, c.

    Returns
    -------
    frame : VisitFrame
        Chips with all image HDUs (coefficient arrays as (300, ncoef)),
        ``tellstar`` and ``shift`` tables from chip a, and
        ``metadata["plugmap"]`` = {"fiberdata": fiber table with lower-case
        columns, "metadata": plugmap header table}.

    Raises
    ------
    ValueError
        If ``files`` does not have 3 names.

    Examples
    --------
    >>> files = [f"{platedir}/apCframe-{c}-61377012.fits" for c in "abc"]   # doctest: +SKIP
    >>> frame = read_cframes(files)                     # doctest: +SKIP
    >>> frame["a"].flux.shape                           # doctest: +SKIP
    (300, 2048)
    """

    if len(files) != 3:
        raise ValueError("files must contain exactly three chip filenames")
    chips = []
    tellstar = None
    shift = None
    plugmap = None
    for index, filename in enumerate(files):
        with fits.open(filename, memmap=False) as hdul:
            values: dict[str, Any] = {"filename": str(filename),
                                      "header": hdul[0].header.copy()}
            for hdu_index, (field, dtype, _, _) in enumerate(
                IMAGE_EXTENSIONS, start=1
            ):
                values[field] = np.asarray(
                    hdul[hdu_index].data, dtype=dtype
                ).copy()
                if field in ("wcoef", "lsfcoef") and values[field].ndim == 2 \
                        and values[field].shape[1] == 300 and values[field].shape[0] != 300:
                    values[field] = values[field].T.copy()
            chips.append(ChipFrame(**values))
            if index == 0:
                plugmap = {
                    "fiberdata": _lower_columns(Table(hdul[11].data)),
                    "metadata": Table(hdul[12].data),
                }
                tellstar = Table(hdul[13].data)
                shift = Table(hdul[14].data)
    frame = VisitFrame(*chips, tellstar=tellstar, shift=shift)
    frame.metadata["plugmap"] = plugmap
    return frame
