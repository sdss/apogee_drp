"""The merged PSF calibration file: traces, widths and empirical profiles in one file.

Today a PSF exposure has three files per chip: apPSF (trace table, summed PSF
image, TRACESET, WIDTHSET), apEPSF (one table per fiber with the trace and
the profile) and apETrace (the trace rows again).  The merged file holds
all of it once, per chip:

====  ==========  =========================================================
HDU   EXTNAME     Contents
====  ==========  =========================================================
0                 Primary header: the flat's header plus NTRACES, AVGDIST,
                  the inputs (as the apPSF/apEPSF primary headers), and
                  PSFLAYOU = 'MERGED1'.
1     TRACE       One row per trace: ``fiber`` (row index 0-299), ``coef``
                  (trace centre polynomial in pixel x, constant first),
                  ``lo``, ``hi`` (rows of the profile), ``fwhm``,
                  ``gaussy``, ``fluxcoef``.  No trace column: the centre at
                  every column is ``coef`` evaluated there.
2     PROFILE     Profile cube (ntrace, height, nx); trace ``i`` covers rows
                  ``lo[i] .. hi[i]`` in the first ``hi-lo+1`` planes, the
                  rest zero.  Lossless GZIP_2 tile compression, one tile per
                  trace (when written with ``compress=True``).
3     TRACESET    Trace polynomials in x scaled to [-1, 1] (ntrace, ncoeff);
                  cards FUNC, XMIN, XMAX.
4     WIDTHSET    Profile width fits (ntrace, ncoeff); cards FUNC, XMIN,
                  XMAX, PROFTYPE, MEDWID1-4 (and MEDWIDTH,
                  the last of them, as IDL).
====  ==========  =========================================================

The summed PSF image of the old apPSF is not stored: :meth:`PSFFile.image`
rebuilds it from the profiles, as the builder made it.

Readers of the old files (:func:`apogee_drp.apred.psf.loadepsf`,
:func:`apogee_drp.apred.traceextract.read_psf_calibration`) also accept the
merged file, so callers do not change when the builders switch.  Old files,
IDL-built ones included, stay readable as they are.

1. :func:`is_merged` -- whether a file has the merged layout.
2. :func:`write_psf_file` -- write one chip.
3. :func:`read_psf_file` -- read one chip into a :class:`PSFFile`.
4. :func:`merge_psf_files` -- make a merged file from a Python-built
   apPSF + apEPSF pair (for validation and conversion).
5. The switch and the readers' lookups:

   - :func:`merged_enabled` -- whether ``makecal psf`` writes the merged
     file (environment variable ``APOGEE_PSF_MERGED``; default off, so
     the builder writes apPSF + apEPSF + apETrace as before);
   - :func:`epsf_filename`, :func:`trace_filename` -- the file to read the
     profiles / traces of a PSF exposure from: the apPSF if it is a merged
     file, else the apEPSF / apETrace;
   - :func:`load_trace`, :func:`open_epsf` -- read the traces (as apETrace
     HDU 0) and the profiles (as the apEPSF HDUList) from either layout.

   The readers decide per file, whatever the switch says, so old products
   and merged ones can be mixed.

Examples
--------
>>> write_psf_file('apPSF-a-58190002.fits', epsf=profiles,
...                coef=solution.coefficients, traceset=tset, widthset=wset)
>>> p = read_psf_file('apPSF-a-58190002.fits')
>>> profiles = p.epsf()          # as psf.loadepsf returns them
>>> image = p.image()            # the summed PSF image
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os

import numpy as np
from astropy.io import fits

__all__ = ["PSFFile", "is_merged", "write_psf_file", "read_psf_file",
           "merge_psf_files", "merged_enabled", "epsf_filename",
           "trace_filename", "load_trace", "open_epsf", "LAYOUT", "SWITCH"]

LAYOUT = "MERGED1"
# Environment variable that makes makecal psf write the merged file
SWITCH = "APOGEE_PSF_MERGED"


# ---------------------------------------------------------------------------
# 1. Which layout
# ---------------------------------------------------------------------------

def is_merged(filename):
    """True if ``filename`` is a merged PSF file (it has a PROFILE HDU).

    Parameters
    ----------
    filename : str or Path

    Returns
    -------
    bool
    """
    # Only the first headers are read: an old apEPSF has one HDU per fiber.
    # An empty or unreadable file is not a merged file (the caller's usual
    # reader then reports it).
    try:
        with fits.open(str(filename), memmap=False, lazy_load_hdus=True) as hdul:
            if str(hdul[0].header.get("PSFLAYOU", "")).strip() == LAYOUT:
                return True
            try:
                return hdul[2].header.get("EXTNAME", "").strip().upper() == "PROFILE"
            except IndexError:
                return False
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 2. Writing
# ---------------------------------------------------------------------------

def _compressed_hdu(cube, name):
    """Lossless GZIP_2 tile-compressed HDU, one tile per trace."""
    kwargs = dict(compression_type="GZIP_2", quantize_level=0.0, name=name)
    shape = (1,) + cube.shape[1:]
    try:   # astropy >= 5.3 (numpy order)
        return fits.CompImageHDU(cube, tile_shape=shape, **kwargs)
    except TypeError:   # older astropy: tile_size in FITS order
        return fits.CompImageHDU(cube, tile_size=shape[::-1], **kwargs)


def write_psf_file(filename, *, epsf, coef, fwhm=None, gaussy=None,
                   fluxcoef=None, traceset=None, widthset=None, header=None,
                   compress=True, dtype=np.float32, nx=2048):
    """Write one chip's merged PSF file.

    Parameters
    ----------
    filename : str or Path
        Output file (overwritten).
    epsf : sequence of dict
        One profile per trace, as :func:`~apogee_drp.apred.psf.loadepsf`
        returns them: ``fiber``, ``lo``, ``hi``, ``img`` (hi-lo+1, nx).  A
        ``cent`` entry is ignored (the centre is ``coef``).
    coef : ndarray, shape (ntrace, ncoeff)
        Trace centre polynomial of each profile, pixel x, constant first.
    fwhm, gaussy : ndarray, shape (ntrace,), optional
        Gaussian FWHM and centre at the middle column.  Default NaN.
    fluxcoef : ndarray, shape (ntrace, n), optional
        Flux polynomial of each trace.  Default zeros (5 terms).
    traceset, widthset : dict, optional
        ``func``, ``xmin``, ``xmax``, ``coeff`` (ntrace, ncoeff); the
        widthset may have ``proftype`` and ``medwidth`` (4,).
    header : astropy.io.fits.Header, optional
        Primary header cards.
    compress : bool, optional
        Tile-compress the profiles (lossless GZIP_2).  Default True.
    dtype : numpy dtype, optional
        Type of the stored profiles.  Default float32 (as IDL apEPSF).
    nx : int, optional
        Number of columns.  Default 2048.

    Returns
    -------
    None
    """
    ntrace = len(epsf)
    coef = np.atleast_2d(np.asarray(coef, dtype=np.float64))
    if coef.shape[0] != ntrace:
        raise ValueError("coef has %d rows for %d profiles" % (coef.shape[0], ntrace))
    lo = np.array([int(p["lo"]) for p in epsf], np.int32)
    hi = np.array([int(p["hi"]) for p in epsf], np.int32)
    height = int(np.max(hi - lo + 1)) if ntrace else 1
    # 1. Profile cube, zero padded
    cube = np.zeros((ntrace, height, nx), dtype=dtype)
    for i, p in enumerate(epsf):
        img = np.asarray(p["img"])
        if img.shape != (hi[i] - lo[i] + 1, nx):
            raise ValueError("profile %d has shape %s, lo/hi say %s"
                             % (i, img.shape, (hi[i] - lo[i] + 1, nx)))
        cube[i, :img.shape[0]] = img
    # 2. Trace table
    fluxcoef = (np.zeros((ntrace, 5)) if fluxcoef is None
                else np.atleast_2d(np.asarray(fluxcoef, dtype=np.float64)))
    columns = [
        fits.Column("FIBER", "I", array=np.array([int(p["fiber"]) for p in epsf], np.int16)),
        fits.Column("COEF", "%dD" % coef.shape[1], array=coef),
        fits.Column("LO", "J", array=lo),
        fits.Column("HI", "J", array=hi),
        fits.Column("FWHM", "E", array=np.full(ntrace, np.nan, np.float32) if fwhm is None
                    else np.asarray(fwhm, np.float32)),
        fits.Column("GAUSSY", "E", array=np.full(ntrace, np.nan, np.float32) if gaussy is None
                    else np.asarray(gaussy, np.float32)),
        fits.Column("FLUXCOEF", "%dD" % fluxcoef.shape[1], array=fluxcoef),
    ]
    table = fits.BinTableHDU.from_columns(columns, name="TRACE")
    # 3. Primary header
    primary = fits.PrimaryHDU(header=None if header is None else header.copy())
    primary.header["PSFLAYOU"] = (LAYOUT, "PSF file layout (psffile.py)")
    primary.header["NTRACES"] = ntrace
    primary.header["NTRACE"] = ntrace
    hdus = [primary, table,
            _compressed_hdu(cube, "PROFILE") if compress else fits.ImageHDU(cube, name="PROFILE")]
    # 4. Trace and width sets
    for name, tset in (("TRACESET", traceset), ("WIDTHSET", widthset)):
        if tset is None:
            hdus.append(fits.ImageHDU(name=name))
            continue
        h = fits.ImageHDU(np.asarray(tset["coeff"], dtype=np.float64), name=name)
        h.header["FUNC"] = tset["func"]
        h.header["XMIN"] = float(tset["xmin"])
        h.header["XMAX"] = float(tset["xmax"])
        if "proftype" in tset:
            h.header["PROFTYPE"] = int(tset["proftype"])
        medwidth = list(tset.get("medwidth", []))
        if len(medwidth) == 4:
            h.header["MEDWIDTH"] = float(medwidth[3])
            for k, v in enumerate(medwidth):
                h.header["MEDWID%d" % (k + 1)] = float(v)
        hdus.append(h)
    tmp = str(filename) + ".tmp"
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, str(filename))


# ---------------------------------------------------------------------------
# 3. Reading
# ---------------------------------------------------------------------------

@dataclass
class PSFFile:
    """One chip of a merged PSF file.

    Attributes
    ----------
    header : astropy.io.fits.Header
        Primary header.
    trace : numpy record array
        TRACE table, lower-case names: fiber, coef, lo, hi, fwhm, gaussy,
        fluxcoef.
    profiles : ndarray, shape (ntrace, height, nx)
        The zero-padded profile cube.
    traceset, widthset : dict or None
        ``func``, ``xmin``, ``xmax``, ``coeff`` (and ``proftype``).
    """

    header: fits.Header
    trace: np.ndarray
    profiles: np.ndarray
    traceset: dict | None = None
    widthset: dict | None = None
    filename: str = field(default="")

    @property
    def ntrace(self):
        return len(self.trace)

    def centers(self):
        """Trace centre of every trace at every column, (ntrace, nx), from
        ``coef`` (constant first)."""
        nx = self.profiles.shape[2]
        x = np.arange(nx, dtype=np.float64)
        coef = np.atleast_2d(np.asarray(self.trace["coef"], dtype=np.float64))
        out = np.zeros((len(coef), nx))
        for k in range(coef.shape[1] - 1, -1, -1):
            out = out * x + coef[:, k:k + 1]
        return out

    def epsf(self, cent=True):
        """The profiles as :func:`~apogee_drp.apred.psf.loadepsf` returns
        them: a list of dicts ``fiber``, ``lo``, ``hi``, ``img`` (and
        ``cent`` from ``coef`` when ``cent``, rounded to float32 as the
        builder writes it to apEPSF)."""
        centers = self.centers() if cent else None
        out = []
        for i, row in enumerate(self.trace):
            lo, hi = int(row["lo"]), int(row["hi"])
            p = {"fiber": int(row["fiber"]), "lo": lo, "hi": hi,
                 "img": np.array(self.profiles[i, :hi - lo + 1], dtype=np.float64)}
            if cent:
                p["cent"] = centers[i].astype(np.float32).astype(np.float64)
            out.append(p)
        return out

    def image(self, ny=2048):
        """The summed PSF image (ny, nx), as the old apPSF HDU 2."""
        nx = self.profiles.shape[2]
        image = np.zeros((ny, nx), np.float32)
        for i, row in enumerate(self.trace):
            lo, hi = int(row["lo"]), int(row["hi"])
            image[lo:hi + 1] += np.nan_to_num(self.profiles[i, :hi - lo + 1])
        return image


def _tset(hdu):
    if hdu is None or hdu.data is None:
        return None
    t = {"func": str(hdu.header.get("FUNC", "poly")).strip(),
         "xmin": float(hdu.header.get("XMIN", 0.0)),
         "xmax": float(hdu.header.get("XMAX", 2047.0)),
         "coeff": np.atleast_2d(np.asarray(hdu.data, dtype=np.float64))}
    if "PROFTYPE" in hdu.header:
        t["proftype"] = int(hdu.header["PROFTYPE"])
    if all("MEDWID%d" % k in hdu.header for k in range(1, 5)):
        t["medwidth"] = np.array([hdu.header["MEDWID%d" % k] for k in range(1, 5)])
    return t


def read_psf_file(filename):
    """Read one chip's merged PSF file.

    Parameters
    ----------
    filename : str or Path

    Returns
    -------
    PSFFile

    Raises
    ------
    ValueError
        If the file is not a merged PSF file.
    """
    with fits.open(str(filename), memmap=False) as hdul:
        byname = {h.header.get("EXTNAME", "").strip().upper(): h for h in hdul[1:]}
        if "PROFILE" not in byname or "TRACE" not in byname:
            raise ValueError(str(filename) + " is not a merged PSF file")
        trace = np.array(byname["TRACE"].data)
        trace = trace.view(np.recarray)
        trace.dtype.names = tuple(n.lower() for n in trace.dtype.names)
        profiles = np.asarray(byname["PROFILE"].data)
        return PSFFile(header=hdul[0].header.copy(), trace=trace,
                       profiles=profiles, traceset=_tset(byname.get("TRACESET")),
                       widthset=_tset(byname.get("WIDTHSET")), filename=str(filename))


# ---------------------------------------------------------------------------
# 4. Converting a Python-built apPSF + apEPSF pair
# ---------------------------------------------------------------------------

def merge_psf_files(psffile, epsffile, outfile, *, compress=True, dtype=np.float32):
    """Write a merged file from a Python-built apPSF and apEPSF of one chip.

    The trace polynomial comes from the apPSF TRACE ``coef`` (pixel x, as
    the Python builder writes it); the profiles from the apEPSF.  IDL-built
    files are not converted: their TRACE table comes from a different trace
    finder than their profiles.

    Parameters
    ----------
    psffile, epsffile, outfile : str or Path
    compress : bool, optional
        Default True.
    dtype : numpy dtype, optional
        Default float32.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the two files' fibers differ.
    """
    from .psf import loadepsf
    from .traceextract import read_psf_calibration
    epsf = loadepsf(epsffile)
    cal = read_psf_calibration(psffile)
    table = cal["trace"]
    fibers = np.array([p["fiber"] for p in epsf])
    if len(table) != len(fibers) or np.any(np.asarray(table["fiber"]) != fibers):
        raise ValueError("apPSF and apEPSF fibers differ")
    from .cal.psfwidth import trace_traceset
    names = table.dtype.names
    nx = np.asarray(epsf[0]["img"]).shape[1]
    with fits.open(str(epsffile), memmap=False) as h:
        header = h[0].header.copy()
    # Older Python apPSF files have the unscaled coefficients as TRACESET
    # (no FUNC card) and placeholder widths (all ones): recompute the
    # TRACESET, and keep a WIDTHSET only if it is a real fit.
    widthset = cal["widthset"]
    if widthset is None or widthset.get("func") == "xpoly":
        widthset = None
    write_psf_file(outfile, epsf=epsf, coef=table["coef"],
                   fwhm=table["fwhm"] if "fwhm" in names else None,
                   gaussy=table["gaussy"] if "gaussy" in names else None,
                   fluxcoef=table["fluxcoef"] if "fluxcoef" in names else None,
                   traceset=trace_traceset(table["coef"], nx=nx), widthset=widthset,
                   header=header, compress=compress, dtype=dtype, nx=nx)


# ---------------------------------------------------------------------------
# 5. The switch, and reading either layout
# ---------------------------------------------------------------------------

def merged_enabled():
    """Whether PSF builds write the merged file.

    The environment variable ``APOGEE_PSF_MERGED`` if it is set (1, true, yes
    or on turns it on, anything else off), else the instance setting
    ``psf_merged`` (default False: apPSF + apEPSF + apETrace).

    Returns
    -------
    bool
    """
    from .. import setting
    value = os.environ.get(SWITCH)
    if value is not None:
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(setting("psf_merged", False))


def _merged_psf(load, num, chip):
    """The apPSF filename of exposure ``num``, chip ``chip``, if it exists and
    is a merged file; else None."""
    filename = str(load.filename("PSF", num=int(num), chip=chip))
    if os.path.exists(filename) and is_merged(filename):
        return filename
    return None


def epsf_filename(load, num, chip):
    """File holding the empirical profiles of PSF exposure ``num``, one chip.

    The apPSF if it is a merged file, else the apEPSF (whether or not it
    exists, so a missing file is reported under its usual name).

    Parameters
    ----------
    load : ApLoad
    num : int
    chip : {'a', 'b', 'c'}

    Returns
    -------
    str
    """
    return _merged_psf(load, num, chip) or str(load.filename("EPSF", num=int(num), chip=chip))


def trace_filename(load, num, chip):
    """File holding the traces of PSF exposure ``num``, one chip: the apPSF
    if it is a merged file, else the apETrace.  See :func:`epsf_filename`."""
    return _merged_psf(load, num, chip) or str(load.filename("ETrace", num=int(num), chip=chip))


def load_trace(filename):
    """Trace rows (ntrace, nx), float32, as apETrace HDU 0 holds them.

    From a merged file, ``coef`` evaluated at every column: the Python
    builder writes apETrace as exactly that, so the values are the same.
    """
    if is_merged(filename):
        return read_psf_file(filename).centers().astype(np.float32)
    return fits.getdata(str(filename), 0)


def open_epsf(filename):
    """The profiles as an apEPSF HDUList (primary + one one-row table per
    trace, columns FIBER, CENT, LO, HI, IMG), for code that reads the HDUs.

    An apEPSF file is opened as it is (the caller closes it); a merged file
    is converted in memory.
    """
    if not is_merged(filename):
        return fits.open(str(filename))
    p = read_psf_file(filename)
    head = p.header.copy()
    head["NTRACE"] = p.ntrace
    hdus = [fits.PrimaryHDU(header=head)]
    for prof in p.epsf():
        img = prof["img"]
        cols = [fits.Column(name="FIBER", format="J", array=[prof["fiber"]]),
                fits.Column(name="CENT", format="%dD" % prof["cent"].size,
                            array=prof["cent"][None, :]),
                fits.Column(name="LO", format="J", array=[prof["lo"]]),
                fits.Column(name="HI", format="J", array=[prof["hi"]]),
                fits.Column(name="IMG", format="%dD" % img.size,
                            dim="(%d,%d)" % (img.shape[1], img.shape[0]),
                            array=img[None, :, :])]
        hdus.append(fits.BinTableHDU.from_columns(cols, name="EPSF%d" % prof["fiber"]))
    return fits.HDUList(hdus)
