"""Read and write any APOGEE file from its declared layout.

A :class:`Layout` lists the HDUs of one file type, in order, as
:class:`HDU` specs.  :func:`read_layout` fills a container (a dataclass
such as :class:`~apogee_drp.datamodel.frame.ChipFrame`) from a file, and
:func:`write_layout` writes a container back.

Reading copes with the variations found in production files:

- An HDU is found by its EXTNAME (or an alias), compared upper case
  without spaces, and otherwise by its position.  Older and IDL-written
  files often have no EXTNAMEs.
- Some older files keep the first data array in the primary HDU instead
  of an empty primary plus extensions (e.g. old apLSF), and the reverse.
  The offset is detected and remembered, so the file is written back the
  same way.
- When two HDUs share a name (apCframe has an image and a table both
  called TELLURIC), the image/table kind decides.

What was read is remembered in ``container.io`` (an :class:`IOInfo`):
each HDU's header, the on-disk dtypes, the table column definitions and
any HDUs the layout doesn't describe.  Writing uses these, so reading a
file and writing it back gives the same file.  A container built from
scratch is written with the layout's names, types and header cards.

In memory, per-fiber coefficient arrays are (nfiber, ncoef) (``transpose``
in the spec) and table column names are lower case.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits
from astropy.table import Table

# Header keywords that describe the data layout; astropy writes them
# itself, so they are dropped from a remembered header before reuse.
_STRUCTURAL = ("SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT",
               "GCOUNT", "TFIELDS", "BZERO", "BSCALE", "THEAP", "CHECKSUM",
               "DATASUM")
_COLUMN_KEYS = ("TTYPE", "TFORM", "TDIM", "TUNIT", "TNULL", "TSCAL", "TZERO",
                "TDISP")


@dataclass(frozen=True)
class HDU:
    """One HDU of a file layout.

    Attributes
    ----------
    field : str or None
        Container attribute that holds the data.  None for an HDU that is
        only a header (the usual empty primary HDU).
    extname : str
        EXTNAME written for new data ("" for none).
    aliases : tuple of str
        Other names accepted when reading.
    kind : {"image", "table"}
        Image or binary table.
    dtype : str, optional
        On-disk type for new data, e.g. ``"f4"``.  Data read from a file
        keeps its own type.
    transpose : bool
        Stored transposed: (ncoef, nfiber) on disk, (nfiber, ncoef) in
        memory.
    optional : bool
        May be missing from a file.
    repeat : bool
        Take every remaining HDU of this kind, as a list (apEPSF has one
        table per fiber, apTelluric one image per airmass).
    fill : float, optional
        Value written in place of non-finite numbers.
    cards : tuple of (str, object)
        Header cards for new data, e.g. ``(("BUNIT", "Flux (ADU)"),)``.
    history : tuple of str
        HISTORY lines for new data.
    case : {"upper", "lower"}
        Column-name case for a new table.
    compress : (str, float), optional
        Write a new image as a tile-compressed HDU: (compression type,
        quantization step).  A float image is quantized to the step given
        (absolute, in the image's units) before compressing, e.g.
        ``("RICE_1", 0.01)``; step 0 with a GZIP type is lossless.  Not
        for the primary HDU.
    """

    field: Optional[str]
    extname: str = ""
    aliases: Tuple[str, ...] = ()
    kind: str = "image"
    dtype: Optional[str] = None
    transpose: bool = False
    optional: bool = False
    repeat: bool = False
    fill: Optional[float] = None
    cards: Tuple[Tuple[str, Any], ...] = ()
    history: Tuple[str, ...] = ()
    compress: Optional[Tuple[str, float]] = None
    case: str = "upper"

    def names(self) -> set:
        """Normalized names this HDU is recognized by."""
        return {_norm(n) for n in (self.extname,) + tuple(self.aliases) if n}


@dataclass(frozen=True)
class Layout:
    """The HDUs of one file type.

    Attributes
    ----------
    kind : str
        File type, e.g. ``"Cframe"``.
    container : type
        Class the file is read into.
    hdus : tuple of HDU
        All HDUs in order; ``hdus[0]`` is the primary HDU.
    root : str, optional
        ``ApLoad.filename`` root for the file names.  Default ``kind``.
    chips : tuple of str or None
        Chips there is one file each for; None for a file without chip.
    description : str
        One line saying what the file is.
    """

    kind: str
    container: type
    hdus: Tuple[HDU, ...]
    root: Optional[str] = None
    chips: Optional[Tuple[str, ...]] = ("a", "b", "c")
    description: str = ""

    @property
    def filename_root(self) -> str:
        """The ``ApLoad.filename`` root."""
        return self.root or self.kind

    def spec(self, name: str) -> HDU:
        """The HDU spec of a field."""
        for hdu in self.hdus:
            if hdu.field == name:
                return hdu
        raise KeyError(f"{self.kind} has no HDU for field {name!r}")


@dataclass
class IOInfo:
    """What was read from a file, so it can be written back the same way.

    Attributes
    ----------
    headers : dict
        Header of each HDU, by field (the primary header is the
        container's ``header``).
    dtypes : dict
        On-disk dtype of each image, by field.
    columns : dict
        Column definitions of each table (list of dicts of name, format,
        dim, unit, null, bscale, bzero, disp), by field.
    extra_hdus : list
        HDUs in the file that the layout doesn't describe; written back at
        the end.
    placeholders : dict
        Header of an empty HDU found where a field belongs (IDL writes an
        empty image for an empty structure, e.g. apPlate PAIR of an
        undithered visit), by field.  The field is None and the empty HDU
        is written back in its place.
    primary_offset : int
        -1 when the file had the first data array in the primary HDU while
        the layout has an empty primary; +1 for the reverse; 0 otherwise.
    filename : str
        The file read.
    partial : bool
        Only some fields were read (``read_layout(fields=...)``); such a
        container can't be written back.
    """

    headers: Dict[str, Any] = field(default_factory=dict)
    dtypes: Dict[str, Any] = field(default_factory=dict)
    columns: Dict[str, Any] = field(default_factory=dict)
    extra_hdus: List[Any] = field(default_factory=list)
    placeholders: Dict[str, Any] = field(default_factory=dict)
    primary_offset: int = 0
    filename: str = ""
    partial: bool = False


class FileData:
    """Mixin for containers: gives them the ``io`` record of what was read."""

    @property
    def io(self) -> IOInfo:
        """What was read from the file (created empty when first used)."""
        info = self.__dict__.get("_io")
        if info is None:
            info = IOInfo()
            self.__dict__["_io"] = info
        return info


def _norm(name: Any) -> str:
    """EXTNAME normalized for comparison: upper case, no spaces."""
    return str(name or "").replace(" ", "").upper()


def _is_image(hdu) -> bool:
    return isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU))


def _is_table(hdu) -> bool:
    # In older astropy (5.x, as at Utah) CompImageHDU is a subclass of
    # BinTableHDU, as it is stored as one: a compressed image is not a table.
    return isinstance(hdu, fits.BinTableHDU) and not isinstance(hdu, fits.CompImageHDU)


def _has_data(hdu) -> bool:
    return hdu.header.get("NAXIS", 0) > 0 if _is_image(hdu) else True


def _kind_matches(hdu, kind: str) -> bool:
    if kind == "table":
        return _is_table(hdu)
    return _is_image(hdu) and _has_data(hdu)


def _clean_header(header: fits.Header, *, table: bool = False) -> fits.Header:
    """Copy of a header without the cards astropy writes itself.

    This also drops the stray ``SIMPLE = T`` that IDL MWRFITS leaves as
    the second card of some extension headers (apDark, apLSF): it is not
    valid in an extension and astropy won't write it.
    """
    out = header.copy()
    for key in list(out.keys()):
        base = key.rstrip("0123456789") if key not in ("", "HISTORY", "COMMENT") else key
        if key in _STRUCTURAL or key.startswith("NAXIS") or (
                table and base in _COLUMN_KEYS):
            del out[key]
    return out


def _set(container, name: str, value) -> None:
    """Store a field on the container, or in its ``extra`` dict."""
    if name in getattr(container, "__dataclass_fields__", {}):
        setattr(container, name, value)
    elif isinstance(getattr(container, "extra", None), dict):
        container.extra[name] = value
    else:
        raise AttributeError(
            f"{type(container).__name__} has no field {name!r} and no extra dict")


def _get(container, name: str):
    """A field from the container or its ``extra`` dict (None if absent)."""
    if name in getattr(container, "__dataclass_fields__", {}):
        return getattr(container, name)
    extra = getattr(container, "extra", None)
    if isinstance(extra, dict):
        return extra.get(name)
    return None


def _image_to_memory(hdu, spec: HDU, info: IOInfo, name: str):
    data = np.array(hdu.data)              # a copy, independent of the file
    info.dtypes[name] = data.dtype
    if spec.transpose and data.ndim == 2:
        data = data.T.copy()
    return data


def _table_to_memory(hdu, info: IOInfo, name: str) -> Table:
    info.columns[name] = [
        {"name": c.name, "format": str(c.format), "dim": c.dim, "unit": c.unit,
         "null": c.null, "bscale": c.bscale, "bzero": c.bzero, "disp": c.disp}
        for c in hdu.columns]
    if hdu.data is None or len(hdu.columns) == 0:
        return Table()
    table = Table(hdu.data, copy=True)
    for col in table.colnames:
        if col != col.lower():
            table.rename_column(col, col.lower())
    return table


def _match(hdul, spec: HDU, index: int, used: set, claimed: set, last: int):
    """Index in ``hdul`` of the HDU for ``spec``.

    By EXTNAME, else at layout position ``index``, else the first unused
    HDU of the right kind after ``last`` (the previous match), since a
    missing optional HDU shifts the positions of the later ones.
    """
    names = spec.names()
    if names:
        # Exact names first: "WAVEPARS" and "WAVE PARS" are different HDUs
        # of an apWave file.
        exact = {str(n).strip().upper() for n in (spec.extname,) + tuple(spec.aliases) if n}
        for test, wanted in ((lambda h: str(h.header.get("EXTNAME", "")).strip().upper(), exact),
                             (lambda h: _norm(h.header.get("EXTNAME")), names)):
            for j, hdu in enumerate(hdul):
                if j not in used and test(hdu) in wanted and _kind_matches(hdu, spec.kind):
                    return j
    def usable(j):
        hdu = hdul[j]
        name = _norm(hdu.header.get("EXTNAME"))
        # A named HDU goes only to a spec that knows the name (or, for a
        # spec without names, to one no other spec claims).
        return (j not in used and _kind_matches(hdu, spec.kind)
                and (not name or name in names
                     or (not names and name not in claimed)))

    if 0 <= index < len(hdul) and usable(index):
        return index
    for j in range(last + 1, len(hdul)):
        if usable(j):
            return j
    return None


def _parse_fields(fields, layout: Layout):
    """Parse the ``fields`` argument of :func:`read_layout`.

    Parameters
    ----------
    fields : str or sequence of str
        Field names; ``"name[k]"`` selects item ``k`` of a repeated HDU.
    layout : Layout

    Returns
    -------
    dict
        {field: None for all of it, or the set of item indices wanted}.

    Raises
    ------
    ValueError
        For a field the layout doesn't have, or an index on a field that
        isn't a repeated HDU.
    """
    known = {spec.field: spec for spec in layout.hdus if spec.field}
    wanted: Dict[str, Any] = {}
    for item in ([fields] if isinstance(fields, str) else fields):
        item = str(item).strip()
        index = None
        if item.endswith("]") and "[" in item:
            item, _, rest = item.partition("[")
            index = int(rest[:-1])
        if item not in known:
            raise ValueError(f"{layout.kind} has no field {item!r}")
        if index is None:
            wanted[item] = None
        elif not known[item].repeat:
            raise ValueError(f"{layout.kind}: {item} is not a repeated HDU")
        elif item not in wanted or wanted[item] is not None:
            wanted.setdefault(item, set()).add(index)
    return wanted


def read_layout(filename: str | Path, layout: Layout, container=None, *,
                fields=None):
    """Read one file into a container.

    Parameters
    ----------
    filename : str or Path
        The file.
    layout : Layout
        Its layout.
    container : object, optional
        Container to fill; default a new ``layout.container`` built with
        ``layout.container.empty()``.
    fields : str or sequence of str, optional, keyword-only
        Read only these fields' data (the primary header is always read);
        the other fields are None.  ``"name[k]"`` reads item ``k`` of a
        repeated HDU (the list has None for the items not read).  An
        empty sequence reads the primary header only.  Default: all.
        HDUs are still matched as for a full read, so a required HDU
        missing from the file is still an error.

    Returns
    -------
    container
        With every field of the layout set (None for a missing optional
        HDU), ``header`` (primary header), ``filename`` and ``io``.  After
        a partial read ``io.partial`` is True and the container can't be
        written.

    Raises
    ------
    FileNotFoundError
        If the file doesn't exist.
    ValueError
        If a required HDU isn't in the file, or ``fields`` names an
        unknown field.
    """
    filename = str(filename)
    if not Path(filename).exists():
        raise FileNotFoundError(filename)
    wanted = None if fields is None else _parse_fields(fields, layout)
    obj = container if container is not None else empty_container(layout.container)
    info = obj.io
    info.filename = filename
    info.partial = wanted is not None
    with fits.open(filename, memmap=False, uint=True) as hdul:
        hdul = list(hdul)
        primary = layout.hdus[0]
        file_primary_data = _has_data(hdul[0])
        if primary.field is None and file_primary_data:
            offset = -1
        elif primary.field is not None and not file_primary_data and len(hdul) > 1:
            offset = 1
        else:
            offset = 0
        info.primary_offset = offset
        _set(obj, "header", hdul[0].header.copy())
        _set(obj, "filename", filename)
        # HDU 0 is only a header unless it holds a layout field.
        used = {0} if (primary.field is None and offset == 0) or offset == 1 else set()
        last = -1
        claimed = set()
        for spec in layout.hdus:
            claimed |= spec.names()
        for index, spec in enumerate(layout.hdus):
            if spec.field is None:
                continue
            position = index + offset
            take = True if wanted is None else (spec.field in wanted)
            if spec.repeat:
                items, headers = [], []
                # Start right after the previous match if that is earlier
                # than the layout position: a missing optional HDU before
                # the repeated ones shifts them forward.
                for j in range(max(min(position, last + 1), 0), len(hdul)):
                    if j in used or not _kind_matches(hdul[j], spec.kind):
                        continue
                    used.add(j)
                    name = f"{spec.field}[{len(items)}]"
                    if not take or (wanted is not None and wanted[spec.field] is not None
                                    and len(items) not in wanted[spec.field]):
                        items.append(None)
                    elif spec.kind == "table":
                        items.append(_table_to_memory(hdul[j], info, name))
                    else:
                        items.append(_image_to_memory(hdul[j], spec, info, name))
                    headers.append(hdul[j].header.copy())
                if not items and not spec.optional:
                    raise ValueError(f"{filename}: no {spec.kind} HDUs for {spec.field}")
                info.headers[spec.field] = headers
                _set(obj, spec.field, items if items and take else None)
                continue
            j = _match(hdul, spec, position, used, claimed, last)
            if j is None and 0 < position < len(hdul) and position not in used \
                    and not _has_data(hdul[position]) and _is_image(hdul[position]) \
                    and (not _norm(hdul[position].header.get("EXTNAME"))
                         or _norm(hdul[position].header.get("EXTNAME")) in spec.names()):
                # An empty HDU where this field belongs: no data.
                used.add(position)
                last = max(last, position)
                info.placeholders[spec.field] = hdul[position].header.copy()
                _set(obj, spec.field, None)
                continue
            if j is None:
                if spec.optional:
                    _set(obj, spec.field, None)
                    continue
                raise ValueError(
                    f"{filename}: no {spec.kind} HDU for {spec.field!r} "
                    f"(EXTNAME {spec.extname!r} or position {position})")
            used.add(j)
            last = max(last, j)
            hdu = hdul[j]
            if j == 0:
                # Data in the primary HDU: its header is the file header.
                info.headers[spec.field] = None
            else:
                info.headers[spec.field] = hdu.header.copy()
            if not take:
                _set(obj, spec.field, None)
            elif spec.kind == "table":
                _set(obj, spec.field, _table_to_memory(hdu, info, spec.field))
            else:
                _set(obj, spec.field, _image_to_memory(hdu, spec, info, spec.field))
        if wanted is None:
            info.extra_hdus = [_copy_hdu(hdul[j]) for j in range(1, len(hdul))
                               if j not in used]
    return obj


def _copy_hdu(hdu):
    """An independent copy of an extension HDU."""
    header = hdu.header.copy()
    if _is_table(hdu):
        return fits.BinTableHDU(data=None if hdu.data is None else hdu.data.copy(),
                                header=header)
    return fits.ImageHDU(data=None if hdu.data is None else np.array(hdu.data),
                         header=header)


def empty_container(cls):
    """A container with every required field None."""
    from dataclasses import MISSING, fields
    if hasattr(cls, "empty"):
        return cls.empty()
    kwargs = {f.name: None for f in fields(cls)
              if f.default is MISSING and f.default_factory is MISSING and f.init}
    return cls(**kwargs)


def compressed_hdu(data, header=None):
    """A lossless tile-compressed image HDU, fpack style.

    Floats use GZIP_2 (byte-shuffled gzip) without quantization, so they
    come back bit for bit; integers up to 32 bits use RICE_1.  64-bit
    integers are returned as a plain ImageHDU (astropy 5, as at Utah, can't
    compress them).  The header is kept uncompressed.
    """
    data = np.ascontiguousarray(data)
    if data.dtype.kind in "iu":
        if data.dtype.itemsize > 4:
            return fits.ImageHDU(data, header=header)
        return fits.CompImageHDU(data, header=header, compression_type="RICE_1")
    return fits.CompImageHDU(data, header=header, compression_type="GZIP_2",
                             quantize_level=0.0)


def _image_hdu(value, spec: HDU, info: IOInfo, name: str, header, *, primary=False,
               compress=False):
    data = np.asarray(value)
    if spec.transpose and data.ndim == 2:
        data = data.T
    target = info.dtypes.get(name) or (np.dtype(spec.dtype) if spec.dtype else None)
    if target is not None and data.dtype != target:
        data = data.astype(target)
    if spec.fill is not None and data.dtype.kind == "f":
        bad = ~np.isfinite(data)
        if bad.any():
            data = data.copy()
            data[bad] = spec.fill
    data = np.ascontiguousarray(data)
    if header is None:
        header = new_header(spec)
    else:
        header = _clean_header(header)
    if primary:
        return fits.PrimaryHDU(data, header=header)
    if spec.compress is not None:
        ctype, step = spec.compress
        # A negative quantize_level is an absolute step (cfitsio convention).
        return fits.CompImageHDU(data, header=header, compression_type=ctype,
                                 quantize_level=-abs(float(step)))
    if compress and data.ndim > 0 and data.size > 0:
        return compressed_hdu(data, header)
    return fits.ImageHDU(data, header=header)


def new_header(spec: HDU) -> fits.Header:
    """Header of a new HDU: EXTNAME, then ``spec.cards`` and HISTORY lines.

    EXTNAME gets the comment astropy gives it (``ImageHDU(name=...)``).
    A spec whose cards include EXTNAME puts it there instead of first,
    with the comment, if any, given in the card (some writers set it after
    the other cards, without comment).
    """
    header = fits.Header()
    if spec.extname and "EXTNAME" not in (key for key, _ in spec.cards):
        header["EXTNAME"] = (spec.extname, "extension name")
    for key, value in spec.cards:
        header[key] = value
    for line in spec.history:
        header.add_history(line)
    return header


def _table_hdu(value, spec: HDU, info: IOInfo, name: str, header) -> fits.BinTableHDU:
    table = value if isinstance(value, Table) else Table(value)
    coldefs = info.columns.get(name)
    if len(table.colnames) == 0:
        hdu = fits.BinTableHDU()
    elif coldefs is not None and [c["name"].lower() for c in coldefs] == \
            [c.lower() for c in table.colnames]:
        # Same columns as read: reuse their definitions (names, formats,
        # TDIM, units) so the table is written exactly as it was.
        cols = []
        for col, colname in zip(coldefs, table.colnames):
            array = np.asarray(table[colname])
            cols.append(fits.Column(array=array, **col))
        hdu = fits.BinTableHDU.from_columns(cols, nrows=len(table))
    else:
        out = Table()
        for colname in table.colnames:
            newname = colname.upper() if spec.case == "upper" else colname.lower()
            out[newname] = table[colname]
        hdu = fits.table_to_hdu(out)
    if header is None:
        header = new_header(spec)
    # EXTNAME goes right after TFIELDS (as astropy writes a Table with a
    # name) unless the header read had it after the column cards.
    keys = list(header.keys())
    early = "EXTNAME" in keys and ("TTYPE1" not in keys
                                   or keys.index("EXTNAME") < keys.index("TTYPE1"))
    for card in _clean_header(header, table=True).cards:
        if card.keyword in ("HISTORY", "COMMENT"):
            hdu.header.append(card)
        elif card.keyword == "EXTNAME" and early:
            hdu.header.set("EXTNAME", card.value, card.comment, after="TFIELDS")
        elif card.keyword:
            hdu.header[card.keyword] = (card.value, card.comment)
    return hdu


def _hdu_for(value, spec: HDU, info: IOInfo, name: str, header, compress=False):
    if spec.kind == "table":
        return _table_hdu(value, spec, info, name, header)
    return _image_hdu(value, spec, info, name, header, compress=compress)


def write_layout(container, filename: str | Path, layout: Layout, *,
                 overwrite: bool = True, checksum: bool = False,
                 compress: Optional[bool] = None) -> str:
    """Write a container as one file.

    Parameters
    ----------
    container
        Container with the layout's fields (``header`` for the primary
        header).
    filename : str or Path
        Output file; its directory is created if needed.
    layout : Layout
    overwrite : bool, optional, keyword-only
        Overwrite an existing file.  Default True.
    checksum : bool, optional, keyword-only
        Add CHECKSUM/DATASUM cards.  Default False.
    compress : bool, optional, keyword-only
        Tile-compress the image extensions losslessly
        (:func:`compressed_hdu`); tables and the primary HDU stay
        uncompressed.  Default: when the name ends in ``.fz``.

    Returns
    -------
    filename : str

    Raises
    ------
    ValueError
        If a required field is None, or the container was read only in
        part.
    """
    info = container.io
    if compress is None:
        compress = str(filename).endswith(".fz")
    if info.partial:
        raise ValueError(f"{layout.kind}: {info.filename} was read only in part "
                         "(fields=...) and can't be written")
    header = _get(container, "header")
    header = fits.Header() if header is None else header
    hdus: list = []
    specs = list(layout.hdus)
    primary = specs[0]
    offset = info.primary_offset
    if primary.field is None and offset == -1:
        # First data array goes in the primary HDU, as it was read.
        first = specs[1]
        value = _get(container, first.field)
        hdus.append(_image_hdu(value, first, info, first.field,
                               _clean_header(header), primary=True))
        specs = specs[2:]
    elif primary.field is not None and offset != 1:
        value = _get(container, primary.field)
        if value is None:
            raise ValueError(f"{layout.kind}: {primary.field} is required")
        hdus.append(_image_hdu(value, primary, info, primary.field,
                               _clean_header(header), primary=True))
        specs = specs[1:]
    else:
        hdus.append(fits.PrimaryHDU(header=_clean_header(header)))
        specs = specs[1:] if primary.field is None else specs
    for spec in specs:
        value = _get(container, spec.field)
        if value is None:
            if spec.field in info.placeholders:
                hdus.append(fits.ImageHDU(header=_clean_header(info.placeholders[spec.field])))
                continue
            if spec.optional:
                continue
            raise ValueError(f"{layout.kind}: {spec.field} is required")
        saved = info.headers.get(spec.field)
        if spec.repeat:
            saved = saved or []
            for k, item in enumerate(value):
                h = saved[k] if k < len(saved) else None
                hdus.append(_hdu_for(item, spec, info, f"{spec.field}[{k}]", h, compress))
            continue
        hdus.append(_hdu_for(value, spec, info, spec.field, saved, compress))
    for extra in info.extra_hdus:
        extra = copy.deepcopy(extra)
        if compress and _is_image(extra) and not isinstance(extra, fits.CompImageHDU) \
                and _has_data(extra):
            extra = compressed_hdu(extra.data, _clean_header(extra.header))
        hdus.append(extra)
    # EXTEND as in the file read (IDL writes EXTEND = T even in a
    # single-HDU file; astropy adds it only when there are extensions).
    first = hdus[0].header
    if "EXTEND" in header and "EXTEND" not in first:
        naxis = first.get("NAXIS", 0)
        first.set("EXTEND", header["EXTEND"], after=f"NAXIS{naxis}" if naxis else "NAXIS")
    elif "EXTEND" not in header and len(hdus) == 1 and "EXTEND" in first:
        del first["EXTEND"]
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(str(path), overwrite=overwrite, checksum=checksum,
                               output_verify="silentfix")
    return str(path)
