"""The APOGEE data model: what is inside each pipeline file.

Every file type has a layout (:mod:`.layouts`), and one engine
(:mod:`.fitsio`) reads and writes any layout into a container:

======================  ==================================================
Container               File types
======================  ==================================================
:class:`ChipFrame`      ap2D, ap1X, ap1D, apCframe, apPlate (one chip each);
                        three chips make a :class:`Frame`
:class:`StarSpectrum`   apVisit
calibration classes     apBPM, apDark, apDarkRate, apDetector, apFlat,
                        apLittrow, apPersist, apPSF, apEPSF, apETrace,
                        apFiber, apPSFModel, apSparse, apFlux, apLSF,
                        apWave, apWaveFPI, apTelluric, apLines,
                        apFPILines, and for persistence apPersistModel,
                        apHist, apTrapState, and apHist1D (see :mod:`.calibration`);
                        three chip files make a :class:`ChipSet`
======================  ==================================================

File names come from ``ApLoad`` (sdss-tree) and :mod:`.products`.  A
name ending in ``.fz`` is written tile-compressed, losslessly
(:func:`~apogee_drp.datamodel.fitsio.compressed_hdu`); compressed files
are read like any other.

Examples
--------
>>> from apogee_drp import datamodel as dm
>>> from apogee_drp.utils.apload import ApLoad
>>> load = ApLoad(apred="daily", telescope="apo25m")       # doctest: +SKIP
>>> frame = dm.read("Cframe", load, num=58140013, plate=28708,
...                 mjd=61376, field="104571")              # doctest: +SKIP
>>> frame.chipa.flux.shape                                  # doctest: +SKIP
(300, 2048)
>>> flux = dm.read("Flux", load, num=58140051)              # doctest: +SKIP
>>> flux.chipb.throughput.shape                             # doctest: +SKIP
(300,)
>>> dm.write_files(flux, "Flux", ["a.fits", "b.fits", "c.fits"])  # doctest: +SKIP
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence, Union

from . import calibration
from .calibration import (BPM, EPSF, DarkCal, DarkRate, Detector, FlatCal,
                          FluxCal, LineList, Littrow, LSFCal, LSFMonitor, Persist, PersistHist,
                          PersistModel, PSFCal, QuickSpectra, TrapState,
                          PSFModel, Sparse, TelluricGrid, Trace, WaveCal,
                          WaveFPI)
from .fitsio import HDU, IOInfo, Layout, read_layout, write_layout
from .frame import CHIPS, ChipFrame, ChipSet, Frame
from .layouts import LAYOUTS, layout
from .spectrum import StarSpectrum

PathLike = Union[str, Path]

# File types whose names need the product resolvers in products.py.
_PRODUCT_NAMES = {"DailyWave": "dailywave", "Telluric": "telluric"}


def read_files(kind: str, files: PathLike | Sequence[PathLike], *, fields=None):
    """Read files of a type.

    Parameters
    ----------
    kind : str
        File type, e.g. ``"Cframe"`` or ``"apCframe"`` (see ``LAYOUTS``).
    files : str, Path or sequence of them
        One file, or the chip files in order a, b, c.
    fields : str or sequence of str, optional, keyword-only
        Read only these fields (``"name[k]"`` for one item of a repeated
        HDU; empty for the primary header only).  See
        :func:`~apogee_drp.datamodel.fitsio.read_layout`.  Default: all.

    Returns
    -------
    container, Frame, ChipSet or list
        One file gives its container.  Three chip files give a
        :class:`Frame` (spectra and images) or a :class:`ChipSet`
        (calibrations).  Anything else gives a list.

    Raises
    ------
    FileNotFoundError
        If a file doesn't exist.
    ValueError
        If a file lacks a required HDU, or ``kind`` is unknown.
    """
    lay = layout(kind)
    if isinstance(files, (str, Path)):
        return read_layout(files, lay, fields=fields)
    items = [read_layout(f, lay, fields=fields) for f in files]
    if len(items) == 3 and lay.chips == CHIPS:
        if lay.container is ChipFrame:
            return Frame(*items)
        return ChipSet(*items)
    if len(items) == 1:
        return items[0]
    return items


def write_files(data: Any, kind: str, files: PathLike | Sequence[PathLike], *,
                overwrite: bool = True, checksum: bool = False,
                compress: bool | None = None) -> List[str]:
    """Write a container, or the chips of a Frame/ChipSet, to files.

    Parameters
    ----------
    data : container, Frame, ChipSet or sequence of containers
    kind : str
        File type.
    files : str, Path or sequence
        One name per container (chips a, b, c in order).
    overwrite : bool, optional, keyword-only
        Default True.
    checksum : bool, optional, keyword-only
        Add CHECKSUM/DATASUM.  Default False.
    compress : bool, optional, keyword-only
        Tile-compress the images losslessly.  Default: for names ending in
        ``.fz``.

    Returns
    -------
    list of str
        The files written.

    Raises
    ------
    ValueError
        If the numbers of containers and files differ, or a required
        field is None.
    """
    lay = layout(kind)
    if isinstance(files, (str, Path)):
        files = [files]
    items = list(data) if isinstance(data, (Frame, ChipSet, list, tuple)) else [data]
    if len(items) != len(files):
        raise ValueError(f"{len(items)} containers but {len(files)} file names")
    return [write_layout(item, f, lay, overwrite=overwrite, checksum=checksum,
                         compress=compress)
            for item, f in zip(items, files)]


def filenames(kind: str, load=None, *, apred: str | None = None,
              telescope: str | None = None, **kwargs) -> List[str]:
    """File names of a file type, from ``ApLoad``.

    Parameters
    ----------
    kind : str
        File type.
    load : ApLoad, optional
        Default ``ApLoad(apred=apred, telescope=telescope)``.
    apred, telescope : str, optional, keyword-only
        Used when ``load`` isn't given.
    **kwargs
        ``ApLoad.filename`` arguments: ``num``, ``plate``, ``mjd``,
        ``field``, ``obj``, ...

    Returns
    -------
    list of str
        One name per chip (a, b, c, or the chips of ``layout.chips``),
        or one name for a file without chip.
    """
    lay = layout(kind)
    if load is None:
        from ..utils.apload import ApLoad
        load = ApLoad(apred=apred, telescope=telescope)
    product = _PRODUCT_NAMES.get(lay.kind)
    if product is not None:
        from .products import product_files
        return list(product_files(load, product, kwargs["num"]))[:3]
    if lay.chips is None:
        return [str(load.filename(lay.filename_root, **kwargs))]
    return [str(load.filename(lay.filename_root, chip=chip, **kwargs))
            for chip in lay.chips]


def read(kind: str, load=None, *, apred: str | None = None,
         telescope: str | None = None, fields=None, **kwargs):
    """Read a file type by its identifiers.

    Parameters
    ----------
    kind : str
        File type.
    load : ApLoad, optional
        Gives the file names.  Default ``ApLoad(apred=apred,
        telescope=telescope)``.
    apred, telescope : str, optional, keyword-only
        Used when ``load`` isn't given.
    fields : sequence of str, optional, keyword-only
        Read only these fields (see :func:`read_files`).  Default: all.
    **kwargs
        ``ApLoad.filename`` arguments (``num``, ``plate``, ``mjd``,
        ``field``, ...), as for :func:`filenames`.

    Returns
    -------
    container, Frame or ChipSet
        As :func:`read_files`: one container for a file type without chips,
        all chips otherwise.

    Raises
    ------
    FileNotFoundError
        If a file doesn't exist.
    ValueError
        If ``kind`` is unknown or a file lacks a required HDU.
    """
    return read_files(kind, _one_or_all(filenames(kind, load, apred=apred,
                                                  telescope=telescope, **kwargs)),
                      fields=fields)


def write(data: Any, kind: str, load=None, *, apred: str | None = None,
          telescope: str | None = None, overwrite: bool = True,
          checksum: bool = False, **kwargs) -> List[str]:
    """Write a file type under its pipeline names (see :func:`filenames`
    and :func:`write_files`).

    The exposure spectra that may be compressed (``ApLoad`` ``FZ_ROOTS``:
    1D, 1X) are written as ``.fits.fz`` when their root is in
    ``load.fz_write``, else as ``.fits``, whichever file exists; pass
    ``fz=True`` or ``fz=False`` to choose.  A ``.fits.fz`` name gives a
    compressed file.
    """
    from ..utils.apload import FZ_ROOTS, ApLoad
    if load is None:
        load = ApLoad(apred=apred, telescope=telescope)
    root = layout(kind).filename_root
    if root in FZ_ROOTS and "fz" not in kwargs:
        kwargs["fz"] = root in load.fz_write
    names = filenames(kind, load, **kwargs)
    return write_files(data, kind, _one_or_all(names), overwrite=overwrite,
                       checksum=checksum)


def exists(kind: str, load=None, *, apred: str | None = None,
           telescope: str | None = None, **kwargs) -> bool:
    """Whether all files of a file type exist."""
    return all(Path(f).exists() for f in filenames(kind, load, apred=apred,
                                                   telescope=telescope, **kwargs))


def from_hdus(kind: str, hdus, values: dict):
    """Container of a file type, for a writer that builds its HDUs itself.

    The data are taken from ``values`` and the headers from ``hdus``, the
    HDUs the writer made, in layout order, so :func:`write_files` writes
    them unchanged.  A field whose value is None and whose HDU is present
    is written back as that HDU's empty image.  If the layout has an empty
    primary HDU but the writer put the first data array in it (as the
    Python apLSF writers do), the file keeps it there
    (``io.primary_offset = -1``).  HDUs after those of the layout are kept
    as they are and written after them (``io.extra_hdus``).

    Parameters
    ----------
    kind : str
        File type.
    hdus : astropy.io.fits.HDUList or sequence of HDUs
    values : dict
        Data of each field, as given to the HDUs (a list for a repeated
        HDU); fields not given are None.

    Returns
    -------
    container

    Raises
    ------
    ValueError
        If ``hdus`` has fewer HDUs than ``values`` needs.
    """
    import numpy as np

    import copy
    from astropy.io import fits as _fits

    lay = layout(kind)
    hdus = list(hdus)
    container = lay.container(header=hdus[0].header.copy())
    info = container.io
    # The first data array in the primary HDU, where the layout has none.
    in_primary = (lay.hdus[0].field is None and len(lay.hdus) > 1
                  and isinstance(hdus[0], _fits.PrimaryHDU)
                  and hdus[0].data is not None)
    if in_primary:
        info.primary_offset = -1
    index = 0
    for spec in lay.hdus:
        if spec.field is None:          # header-only primary
            if not in_primary:
                index += 1
            continue
        value = values.get(spec.field)
        if spec.repeat:
            value = list(value or [])
            exts = hdus[index:index + len(value)]
            index += len(value)
        else:
            exts = hdus[index:index + 1]
            index += 1
            if value is None:
                if exts and index > 1:
                    info.placeholders[spec.field] = exts[0].header.copy()
                continue
        if len(exts) < (len(value) if spec.repeat else 1):
            raise ValueError(f"{kind}: no HDU for {spec.field}")
        items = value if spec.repeat else [value]
        out = []
        for k, item in enumerate(items):
            if spec.kind == "image":
                item = np.asarray(item)
                # The writer looks up an item of a repeated HDU as "field[k]".
                key = f"{spec.field}[{k}]" if spec.repeat else spec.field
                info.dtypes[key] = item.dtype
                if spec.transpose and item.ndim == 2:
                    item = item.T
            out.append(item)
        setattr(container, spec.field, out if spec.repeat else out[0])
        if index - len(exts) > 0:       # extension headers (the primary
            headers = [ext.header.copy() for ext in exts]   # one is ``header``)
            info.headers[spec.field] = headers if spec.repeat else headers[0]
    info.extra_hdus = [copy.deepcopy(hdu) for hdu in hdus[index:]]
    return container


def _one_or_all(names: List[str]):
    return names[0] if len(names) == 1 else names


__all__ = [
    "read", "write", "read_files", "write_files", "from_hdus", "filenames", "exists",
    "layout", "LAYOUTS", "Layout", "HDU", "IOInfo", "read_layout", "write_layout",
    "ChipFrame", "Frame", "ChipSet", "StarSpectrum", "CHIPS", "calibration",
    "BPM", "DarkCal", "DarkRate", "Detector", "FlatCal", "Littrow", "Persist",
    "PersistHist", "PersistModel", "QuickSpectra", "TrapState",
    "PSFCal", "EPSF", "Trace", "PSFModel", "Sparse", "FluxCal", "LSFCal",
    "WaveCal", "WaveFPI", "TelluricGrid", "LineList", "LSFMonitor",
]
