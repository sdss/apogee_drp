"""Compare two FITS files HDU by HDU (for the data-model round-trip tests)."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

IGNORED = {"CHECKSUM", "DATASUM"}


def _cards(header):
    plain = {}
    notes = {"HISTORY": [], "COMMENT": []}
    for card in header.cards:
        key = card.keyword
        if key in notes:
            notes[key].append(str(card.value))
        elif key and key not in IGNORED:
            plain[key] = card.value
    return plain, notes


def _same_values(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "SU" and b.dtype.kind in "SU":
        # Trailing padding is not part of a FITS string: IDL pads with
        # spaces, astropy with NULs, and both strip it when reading.
        return bool(np.all(np.char.rstrip(a) == np.char.rstrip(b)))
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.all(a == b))


def compare_files(original, written):
    """Differences between two FITS files, as a list of strings (empty if
    the same): HDU count and types, header cards (any order; HISTORY and
    COMMENT in order; BITPIX of an HDU without data and a SIMPLE card in an
    extension are ignored; strings are compared without trailing padding), image
    dtype/shape/values, table column names, formats, dims and values.
    """
    out = []
    with fits.open(original, memmap=False, uint=True) as a, \
            fits.open(written, memmap=False, uint=True) as b:
        if len(a) != len(b):
            out.append(f"{len(a)} HDUs vs {len(b)}")
        for i, (ha, hb) in enumerate(zip(a, b)):
            if type(ha) is not type(hb):
                out.append(f"HDU {i}: {type(ha).__name__} vs {type(hb).__name__}")
                continue
            pa, na = _cards(ha.header)
            pb, nb = _cards(hb.header)
            if i > 0:
                # IDL leaves SIMPLE = T in some extension headers; it is
                # invalid there and is not written back.
                pa.pop("SIMPLE", None)
            if ha.header.get("NAXIS", 0) == 0 and not isinstance(ha, fits.BinTableHDU):
                # BITPIX means nothing without data, and astropy always
                # writes 8 for an empty primary HDU (IDL writes 16).
                pa.pop("BITPIX", None)
                pb.pop("BITPIX", None)
            if pa != pb:
                keys = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
                out.append(f"HDU {i}: header cards differ: {keys[:12]}")
            if na != nb:
                out.append(f"HDU {i}: HISTORY/COMMENT differ")
            if isinstance(ha, fits.BinTableHDU):
                ca, cb = ha.columns, hb.columns
                sa = [(c.name, str(c.format), c.dim) for c in ca]
                sb = [(c.name, str(c.format), c.dim) for c in cb]
                if sa != sb:
                    out.append(f"HDU {i}: columns {sa[:6]} vs {sb[:6]}")
                    continue
                for c in ca.names:
                    if not _same_values(ha.data[c], hb.data[c]):
                        out.append(f"HDU {i}: column {c} values differ")
            else:
                da, db = ha.data, hb.data
                if (da is None) != (db is None):
                    out.append(f"HDU {i}: data present in one only")
                elif da is not None:
                    if da.dtype != db.dtype:
                        out.append(f"HDU {i}: dtype {da.dtype} vs {db.dtype}")
                    if not _same_values(da, db):
                        out.append(f"HDU {i}: image values differ")
    return out
