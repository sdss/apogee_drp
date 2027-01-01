"""Trace-based spectral extraction: ap2dproc extraction types 1-3 and recentering.

Python port of the IDL extraction routines that ``ap2dproc`` uses with the
apPSF trace calibration (as opposed to the empirical-PSF types 4 and 5,
which live in :mod:`apogee_drp.apred.psf`).  ``ap2d.ap2dproc`` calls these;
nothing in the daily pipeline does today (it extracts with types 4 and 5),
but the types are kept so old reductions can be redone the same way.

What is here, and the IDL it was ported from:

1. :func:`read_psf_calibration` -- reads an apPSF file into the four pieces
   the extraction types use: the TRACE table, the summed PSF image, the
   TRACESET and the WIDTHSET.  Everything in ap2d reads apPSF through it.
   It reads both layouts: the old apPSF and the merged apPSF
   (:mod:`~apogee_drp.apred.psffile`).
2. :func:`imdrizzle` -- flux-conserving fractional shift of an image
   (IDL ``imdrizzle``), used to move the PSF image with the traces.
3. :func:`traceset2xy` -- evaluates an idlspec2d trace set (idlutils
   ``traceset2xy``).
4. :func:`boxcar_extract` -- extraction type 1 (IDL ``apextract``).
5. :func:`psfimage_extract` -- extraction type 2 (IDL ``apextractpsf``).
6. :func:`gaussfit_extract` -- extraction type 3 (``ap_extract_image`` /
   ``ap_extract_row`` in pro/apogeereduce, which call the idlspec2d C
   routine ``extract_row`` and ``calcflux``).  The C routine is ported in
   :func:`_extract_row_c` (numba), keeping its single-precision arithmetic,
   its banded normal matrix (overlaps with the next ``nband`` fibers only)
   and its rejection rules, so the result matches IDL to float precision.
7. :func:`recenter_fit_shift` and :func:`recenter_ln2_shift` -- the
   ``/recenterfit`` and ``/recenterln2`` trace shifts of ``ap2dproc``.

Array conventions: images are numpy ``[row (y), column (x)]`` as read from
the ap2D files, i.e. the transpose of IDL's ``[x, y]``.  Extracted spectra
are returned ``[column, fiber]`` (IDL ``[npix, nfiber]``), as the rest of
``ap2dproc`` expects.

Examples
--------
>>> psfcal = read_psf_calibration('apPSF-b-41530011.fits')
>>> chip = {'flux': flux, 'err': err, 'mask': mask}
>>> out = boxcar_extract(chip, psfcal['trace'])                     # type 1
>>> out, model = psfimage_extract(chip, psfcal['trace'], psfcal['image'])  # type 2
>>> xsol = traceset2xy(psfcal['traceset'])
>>> sigma = traceset2xy(psfcal['widthset'])
>>> out, model = gaussfit_extract(chip, xsol, sigma,
...                               proftype=psfcal['widthset']['proftype'])  # type 3
"""

import math
import numpy as np
from astropy.io import fits
from numba import njit

BADERR = 1.0000000e+10


# ---------------------------------------------------------------------------
# 1. Reading the apPSF trace calibration
# ---------------------------------------------------------------------------

def _hdu(hdulist, name, index):
    """ Return HDU ``name`` (EXTNAME) if present, else HDU number ``index``."""
    for h in hdulist[1:]:
        if h.header.get('EXTNAME', '').strip().upper() == name:
            return h
    if index < len(hdulist):
        return hdulist[index]
    return None


def _coeffset(hdu, default_func='poly'):
    """ Turn a TRACESET/WIDTHSET HDU into an idlspec2d trace-set dict."""
    if hdu is None or hdu.data is None:
        return None
    head = hdu.header
    coeff = np.atleast_2d(np.asarray(hdu.data, dtype=np.float64))   # [ntrace, ncoeff]
    if 'FUNC' in head:
        func = str(head['FUNC']).strip()
        xmin = float(head.get('XMIN', 0.0))
        xmax = float(head.get('XMAX', 2047.0))
    else:
        # The Python PSF builder (cal/psfcal._write_psf) writes the plain
        # x-pixel polynomial coefficients with no FUNC/XMIN/XMAX cards.
        func = 'xpoly'
        xmin, xmax = 0.0, 2047.0
    tset = {'func': func, 'xmin': xmin, 'xmax': xmax, 'coeff': coeff}
    if 'PROFTYPE' in head:
        tset['proftype'] = int(head['PROFTYPE'])
    return tset


def read_psf_calibration(filename):
    """
    Read an apPSF trace calibration file.

    This is the one place ap2d reads apPSF.  It reads the old layout and
    the merged one (PSFLAYOU = 'MERGED1', :mod:`~apogee_drp.apred.psffile`).

    Parameters
    ----------
    filename : str
        The apPSF-[abc]-ID8.fits file of one chip, old or merged layout
        (:mod:`.psffile`).

    Returns
    -------
    psfcal : dict
        ``header``  : primary header (LN2LEVEL etc.).
        ``trace``   : the TRACE table (numpy record array), one row per
                      found trace, with at least ``coef`` (x-pixel
                      polynomial of the trace centre), ``fwhm`` and ``gaussy``.
        ``image``   : the summed, normalised PSF image [2048, 2048] or None.
        ``traceset``: dict ``func``, ``xmin``, ``xmax``, ``coeff``
                      [ntrace, ncoeff] for :func:`traceset2xy`, or None.
        ``widthset``: same, for the Gaussian widths, plus ``proftype``
                      (idlspec2d profile type) when the file has one.

    Examples
    --------
    >>> psfcal = read_psf_calibration('apPSF-a-41530011.fits')
    >>> psfcal['trace']['coef'][0]
    """
    # The merged PSF file (apred/psffile.py): the same pieces, with the PSF
    # image summed from the stored profiles
    from . import psffile
    if psffile.is_merged(filename):
        p = psffile.read_psf_file(filename)
        return {'header': p.header, 'trace': p.trace, 'image': p.image(),
                'traceset': p.traceset, 'widthset': p.widthset}
    with fits.open(filename) as hdul:
        header = hdul[0].header.copy()
        # 1. TRACE table (HDU 1)
        trace = np.array(_hdu(hdul, 'TRACE', 1).data)
        # 2. Summed PSF image (HDU 2)
        imhdu = _hdu(hdul, 'IMAGE', 2)
        image = None if imhdu is None or imhdu.data is None else np.array(imhdu.data)
        # 3-4. TRACESET and WIDTHSET coefficient images (HDUs 3, 4)
        traceset = _coeffset(_hdu(hdul, 'TRACESET', 3))
        widthset = _coeffset(_hdu(hdul, 'WIDTHSET', 4))
    # Lower-case field names, so 'COEF' (IDL) and 'coef' (Python) both work.
    trace = trace.view(np.recarray) if trace.dtype.names else trace
    if trace.dtype.names:
        trace.dtype.names = tuple(n.lower() for n in trace.dtype.names)
    return {'header': header, 'trace': trace, 'image': image,
            'traceset': traceset, 'widthset': widthset}


# ---------------------------------------------------------------------------
# 2. IMDRIZZLE: fractional shift of an image
# ---------------------------------------------------------------------------

def imdrizzle(im, xshift, yshift):
    """
    Shift an image by fractional pixels, conserving flux (IDL ``imdrizzle``).

    Integer part with wrap-around (IDL ``shift``), fractional part by
    sharing each pixel's flux with its neighbour, first in x then in y.
    Computed in single precision, as IDL.

    Parameters
    ----------
    im : numpy array
        Image [ny, nx].
    xshift, yshift : float
        Shifts in columns and rows (positive moves the image up/right).

    Returns
    -------
    out : numpy array
        The shifted image, float32 [ny, nx].

    Examples
    --------
    >>> psfim = imdrizzle(psfim, 0.0, 0.31)   # move the PSF image up 0.31 rows
    """
    im = np.asarray(im, dtype=np.float32)
    xs = np.float32(xshift)
    ys = np.float32(yshift)
    # 1. Integer shifts (the fractional parts are then always >= 0)
    ix = int(np.floor(xs))
    iy = int(np.floor(ys))
    intim = np.roll(im, (iy, ix), axis=(0, 1))
    # 2. Fractional shifts: take that fraction of the flux from the
    #    neighbouring pixel, x first then y
    fx = np.float32(xs - np.float32(ix))
    fy = np.float32(ys - np.float32(iy))
    out = np.roll(intim, 1, axis=1)*fx + intim*np.float32(1.0-fx)
    out = np.roll(out, 1, axis=0)*fy + out*np.float32(1.0-fy)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. TRACESET2XY
# ---------------------------------------------------------------------------

def traceset2xy(tset, xpos=None):
    """
    Evaluate an idlspec2d trace set (idlutils ``traceset2xy``).

    Parameters
    ----------
    tset : dict
        ``func`` ('poly', 'legendre', 'chebyshev', or 'xpoly' for plain
        x-pixel polynomials), ``xmin``, ``xmax`` and ``coeff``
        [ntrace, ncoeff].
    xpos : numpy array, optional
        Positions to evaluate at.  Default ``xmin .. xmax`` in steps of 1.

    Returns
    -------
    ypos : numpy array
        float32 [nx, ntrace] (IDL ``ypos``, which is a float array).

    Examples
    --------
    >>> xsol = traceset2xy(psfcal['traceset'])   # trace centres [2048, ntrace]
    """
    coeff = np.atleast_2d(np.asarray(tset['coeff'], dtype=np.float64))
    ncoeff = coeff.shape[1]
    xmin, xmax = float(tset['xmin']), float(tset['xmax'])
    if xpos is None:
        nx = int(xmax - xmin + 1)
        xpos = np.arange(nx, dtype=np.float32) + np.float32(xmin)
    xpos = np.asarray(xpos, dtype=np.float64)
    func = tset['func'].strip().lower()
    if func == 'xpoly':
        basis = np.polynomial.polynomial.polyvander(xpos, ncoeff-1)
    else:
        # idlutils scales x to [-1, 1] for all three functions
        xmid = 0.5*(xmin + xmax)
        xrange = xmax - xmin
        xvec = 2.0*(xpos - xmid)/xrange
        if func == 'poly':
            basis = np.polynomial.polynomial.polyvander(xvec, ncoeff-1)
        elif func == 'legendre':
            basis = np.polynomial.legendre.legvander(xvec, ncoeff-1)
        elif func == 'chebyshev':
            basis = np.polynomial.chebyshev.chebvander(xvec, ncoeff-1)
        else:
            raise ValueError('Unknown function '+func)
    return (basis @ coeff.T).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Extraction type 1: boxcar (IDL APEXTRACT)
# ---------------------------------------------------------------------------

def _poly_idl(x, coef):
    """
    IDL POLY(x, coef): Horner's rule in the precision of the coefficients
    (float32 for the IDL-built TRACE tables, float64 for the Python ones).
    """
    coef = np.asarray(coef)
    dtype = np.result_type(coef.dtype, np.float32)
    x = np.asarray(x, dtype=dtype)
    y = np.zeros_like(x) + coef[-1].astype(dtype)
    for c in coef[-2::-1]:
        y = (y*x + c.astype(dtype)).astype(dtype)
    return y


def _trace_window(coef, fwhm, nx, ny):
    """ Rows ylo..yhi spanned by a trace +/- fwhm, and the in-trace mask."""
    ymid = _poly_idl(np.arange(nx), coef)
    lo = np.floor(ymid-fwhm)
    hi = np.ceil(ymid+fwhm)
    ylo = int(np.min(np.maximum(lo, 0)))
    yhi = int(np.max(np.minimum(hi, ny-1)))
    yy = np.arange(ylo, yhi+1)[:, None]                  # [num, nx]
    tmask = ((yy >= lo[None, :]) & (yy <= hi[None, :])).astype(np.float32)
    return ylo, yhi, tmask


def boxcar_extract(chip, tracestr, fibers=None):
    """
    Boxcar extraction along the traces (extraction type 1, IDL ``apextract``).

    For each fiber the pixels within ``fwhm`` of the trace centre
    (``floor(y-fwhm) .. ceil(y+fwhm)`` in every column) are summed; errors
    are added in quadrature and the mask bits ORed.

    Parameters
    ----------
    chip : dict
        ``flux``, ``err`` and ``mask`` images [ny, nx].
    tracestr : numpy record array
        TRACE table of the apPSF file (``coef``, ``fwhm``).
    fibers : list, optional
        Trace indices to extract.  Default all.

    Returns
    -------
    outstr : dict
        ``flux``, ``err`` (at least 1) and ``mask`` (bitwise OR), each
        [nx, nfibers].

    Examples
    --------
    >>> out = boxcar_extract(chip, psfcal['trace'])
    """
    flux = np.asarray(chip['flux'], dtype=np.float32)
    err = np.asarray(chip['err'], dtype=np.float32)
    mask = np.asarray(chip['mask'])
    ny, nx = flux.shape
    if fibers is None:
        fibers = np.arange(len(tracestr))
    outflux = np.zeros((nx, len(fibers)), dtype=np.float32)
    outerr = np.zeros((nx, len(fibers)), dtype=np.float32)
    outmask = np.zeros((nx, len(fibers)), dtype=mask.dtype)
    # Loop over the fibers
    for i, ifib in enumerate(fibers):
        # 1. Rows of this trace +/- FWHM, and the mask of pixels inside it
        ylo, yhi, tmask = _trace_window(tracestr['coef'][ifib], tracestr['fwhm'][ifib], nx, ny)
        # 2. Flux: sum of the pixels in the window
        outflux[:, i] = np.sum(flux[ylo:yhi+1]*tmask, axis=0)
        # 3. Error: added in quadrature, at least 1
        outerr[:, i] = np.maximum(np.sqrt(np.sum(err[ylo:yhi+1]**2*tmask, axis=0)), 1)
        # 4. Mask: bitwise OR of the flags of the pixels in the window
        flags = mask[ylo:yhi+1].astype(np.int64)*tmask.astype(np.int64)
        outmask[:, i] = np.bitwise_or.reduce(flags, axis=0)
    return {'flux': outflux, 'err': outerr, 'mask': outmask}


# ---------------------------------------------------------------------------
# 5. Extraction type 2: PSF image (IDL APEXTRACTPSF)
# ---------------------------------------------------------------------------

def _idl_median_nan(arr, axis=0):
    """ IDL MEDIAN(arr, dim=axis+1): NaNs ignored, upper middle for even counts."""
    a = np.sort(arr, axis=axis)                    # NaNs sort to the end
    n = np.sum(np.isfinite(arr), axis=axis)
    idx = np.minimum(n//2, a.shape[axis]-1)
    out = np.take_along_axis(a, np.expand_dims(idx, axis), axis=axis).squeeze(axis)
    out = out.astype(arr.dtype)
    out[n == 0] = np.nan
    return out


def psfimage_extract(chip, tracestr, psfim, fibers=None, nsigthresh=5.0):
    """
    Weighted extraction with the summed PSF image (extraction type 2, IDL
    ``apextractpsf``).

    For each fiber and column: the pixels within ``fwhm`` of the trace with
    PSF image value >= 0.01 are used; pixels more than ``nsigthresh`` sigma
    from (PSF x median per-pixel flux) are rejected; the flux is the
    weighted least-squares amplitude of the PSF image.

    Parameters
    ----------
    chip : dict
        ``flux``, ``err`` and ``mask`` images [ny, nx].
    tracestr : numpy record array
        TRACE table of the apPSF file (``coef``, ``fwhm``).
    psfim : numpy array
        The normalised PSF image [ny, nx] (apPSF HDU 2).
    fibers : list, optional
        Trace indices to extract.  Default all.

    Returns
    -------
    outstr : dict
        ``flux`` (0 where bad), ``err`` (1e9 where bad, at least 1) and
        ``mask`` (bitwise OR of the used pixels, +16 where no good flux),
        each [nx, nfibers].
    model : numpy array
        The 2D model image [ny, nx].

    Examples
    --------
    >>> out, model = psfimage_extract(chip, psfcal['trace'], psfcal['image'])
    """
    flux = np.asarray(chip['flux'], dtype=np.float32)
    err = np.asarray(chip['err'], dtype=np.float32)
    mask = np.asarray(chip['mask'])
    psfim = np.asarray(psfim, dtype=np.float32)
    ny, nx = flux.shape
    if fibers is None:
        fibers = np.arange(len(tracestr))
    outflux = np.zeros((nx, len(fibers)), dtype=np.float32)
    outerr = np.zeros((nx, len(fibers)), dtype=np.float32)
    outmask = np.zeros((nx, len(fibers)), dtype=mask.dtype)
    model = np.zeros((ny, nx), dtype=np.float32)
    one = np.float32(1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        for i, ifib in enumerate(fibers):
            # 1. Rows of this trace +/- FWHM, and the mask of pixels inside it
            ylo, yhi, tmask = _trace_window(tracestr['coef'][ifib], tracestr['fwhm'][ifib], nx, ny)
            psfim1 = psfim[ylo:yhi+1]
            im1 = flux[ylo:yhi+1]*tmask
            # only pixels with a decent PSF value
            pmask = (psfim1*tmask >= 0.01).astype(np.float32)
            # 2. Robust flux estimate: median over the profile of data/PSF
            #    (0/0 = NaN for masked pixels, which the median ignores)
            flux2d = (im1*pmask)/(psfim1*pmask)
            medflux = _idl_median_nan(flux2d, axis=0)
            # 3. Reject pixels more than nsigthresh sigma from that model
            medflux2d = psfim1*medflux[None, :]
            err1 = err[ylo:yhi+1]*tmask
            nsig = (im1-medflux2d)/np.maximum(err1, one)
            bpm = np.where(np.abs(nsig) > nsigthresh, 0, 1).astype(np.float32)
            # 4. Weighted linear least-squares amplitude of the PSF
            fmask = tmask*pmask*bpm
            wt = np.maximum(err1*fmask, one)**2
            terma = np.sum(im1*psfim1*fmask/wt, axis=0)
            termb = np.sum((psfim1*fmask)**2/wt, axis=0)
            finalflux = (terma/termb).astype(np.float32)
            bd2 = ~np.isfinite(finalflux) | (finalflux < 0)
            finalflux[bd2] = 0
            errterma = np.sum(psfim1*fmask, axis=0)
            finalerr = np.sqrt(errterma/termb).astype(np.float32)
            finalerr[bd2] = 1e9
            # 5. Model image
            model[ylo:yhi+1] += psfim1*finalflux[None, :]*pmask
            outflux[:, i] = finalflux
            outerr[:, i] = np.maximum(finalerr, one)
            # 6. Mask: OR of the flags of the used pixels, +16 for no good flux
            flags = mask[ylo:yhi+1].astype(np.int64)*fmask.astype(np.int64)
            outflag = np.bitwise_or.reduce(flags, axis=0)
            outflag[bd2] += 16
            outmask[:, i] = outflag
    return {'flux': outflux, 'err': outerr, 'mask': outmask}, model


# ---------------------------------------------------------------------------
# 6. Extraction type 3: Gaussian PSF fitting (idlspec2d extract_row)
# ---------------------------------------------------------------------------
#
# _extract_row_c is a port of the idlspec2d C routine extract_row.c
# (fit_row with banded Cholesky).  Arrays are float32 and the scalars are
# rounded to float32 where C assigns to a float, so the arithmetic follows
# the C code.  aprofile[k][..] (one profile per trace and coefficient,
# covering pixels xmin..xmax of that trace) is a 2D array here.

MAXEXP = 10.0


@njit(cache=True)
def _find_xlimits(x, xcen, sigma, tsigma):
    """ C findXLimits: pixel range of influence of each trace."""
    nx = x.shape[0]
    ntrace = xcen.shape[0]
    xmin = np.zeros(ntrace, np.int64)
    xmax = np.zeros(ntrace, np.int64)
    place = 0
    for i in range(ntrace):
        diff = np.float32(tsigma*sigma[i])
        while place < nx and x[place] < np.float32(xcen[i]-diff):
            place += 1
        if place >= nx:
            place -= 1
        place2 = place
        while place2 < nx and x[place2] <= np.float32(xcen[i]+diff):
            place2 += 1
        if place2 >= nx:
            place2 -= 1
        xmin[i] = place
        xmax[i] = place2-1
        if xmax[i] == xmin[i]:
            xmax[i] -= 1
        place = xmin[i]
    return xmin, xmax


@njit(cache=True)
def _profile(x, xcen, xmin, xmax, sigma, ncoeff, proftype, out, j0):
    """ C ProfileGauss/Abs3/Abs25/DoubleGauss/... into out[j0:j0+ncoeff]."""
    nx = x.shape[0]
    f32 = np.float32
    if proftype == 2 or proftype == 6:
        denom = f32(1.0/(2.88450*0.89298*sigma))
    else:
        denom = f32(1.0/math.sqrt(6.2832*sigma*sigma))
    denom3 = f32(1.0/(2.88450*0.89298*sigma))
    denom2 = f32(1.0/math.sqrt(6.2832*sigma*sigma))
    sigma2 = f32(2.0*sigma)
    denomd2 = f32(1.0/math.sqrt(6.2832*sigma2*sigma2))
    fwhm2 = f32(2.0*sigma)
    denoml6 = f32(3.1416/(2.0*fwhm2))
    denoml7 = f32(5.0/(fwhm2*3.1416))
    k = 0
    for i in range(xmin, xmax+1):
        for j in range(ncoeff):
            out[j0+j, k] = 0.0
        if i >= 0 and i < nx and ncoeff > 0:
            frac = f32(-0.4)
            while frac <= f32(0.5):
                d = f32(f32(f32(xcen - x[i]) + frac)/sigma)
                if proftype == 2:
                    da = abs(d)
                    epow = f32(d*d*da/3.0)
                    base = f32(math.exp(-epow)*denom) if epow < MAXEXP else f32(0.0)
                    out[j0, k] += base
                    if ncoeff > 1:
                        out[j0+1, k] += f32(base*epow*3.0)
                    if ncoeff > 2:
                        out[j0+2, k] += f32(base*d*da)
                elif proftype == 3:
                    da = abs(d)
                    epow = f32(0.5*d*d)
                    base = f32(0.3*math.exp(-epow)*denom2) if epow < MAXEXP else f32(0.0)
                    epow3 = f32(d*d*da/3.0)
                    base3 = f32(1.7*math.exp(-epow3)*denom3) if epow3 < MAXEXP else f32(0.0)
                    out[j0, k] += f32(base+base3)
                    if ncoeff > 1:
                        out[j0+1, k] += f32(2.0*epow*base + 3.0*epow3*base3)
                    if ncoeff > 2:
                        out[j0+2, k] += f32(d*base + d*da*base3)
                elif proftype == 4:
                    d2 = f32(f32(f32(xcen - x[i]) + frac)/sigma2)
                    epow = f32(0.5*d*d)
                    base = f32(0.9*math.exp(-epow)*denom) if epow < MAXEXP else f32(0.0)
                    epow2 = f32(0.5*d2*d2)
                    base2 = f32(0.1*math.exp(-epow2)*denomd2) if epow < MAXEXP else f32(0.0)
                    out[j0, k] += f32(base+base2)
                    if ncoeff > 1:
                        out[j0+1, k] += f32(2.0*(epow*base + epow2*base2))
                    if ncoeff > 2:
                        out[j0+2, k] += f32(d*base + d2*base2)
                elif proftype == 6 or proftype == 7:
                    if proftype == 6:
                        da = abs(d)
                        epow = f32(d*d*da/3.0)
                    else:
                        da = f32(1.0)
                        epow = f32(d*d/2.0)
                    base = f32(math.exp(-epow)*denom) if epow < MAXEXP else f32(0.0)
                    dl = f32(2.0*f32(f32(xcen - x[i]) + frac)/fwhm2)
                    if proftype == 6:
                        base2 = f32(denoml6/(dl*dl + 1.0))
                    else:
                        base2 = f32(denoml7/(dl*dl + 1.0))
                    out[j0, k] += base
                    if ncoeff > 1 and dl < 0.0:
                        out[j0+1, k] += base2
                    if ncoeff > 2 and dl >= 0.0:
                        out[j0+2, k] += base2
                    if ncoeff > 3:
                        sqbase = f32(d*d*da*base)
                        out[j0+3, k] += sqbase
                        if ncoeff > 4:
                            out[j0+4, k] += f32(d*base)
                        mult = d
                        for jj in range(5, ncoeff):
                            out[j0+jj, k] += f32(mult*sqbase)
                            mult = f32(mult*d)
                else:
                    # proftype 1 (and 10, 11): Gaussian
                    epow = f32(0.5*d*d)
                    base = f32(math.exp(-epow)*denom) if epow < MAXEXP else f32(0.0)
                    out[j0, k] += base
                    if ncoeff > 1:
                        out[j0+1, k] += f32(base*epow*2.0)
                    if ncoeff > 2:
                        out[j0+2, k] += f32(base*d)
                frac = f32(frac + 0.2)
            norm = f32(10.0) if proftype == 3 else f32(5.0)
            for j in range(ncoeff):
                out[j0+j, k] = f32(out[j0+j, k]/norm)
        k += 1


@njit(cache=True)
def _gauss_wings(x, xcen, xmin, xmax, contribution, out, j0, ncoeff):
    """ C AddGaussWings (sigma 10 px)."""
    nx = x.shape[0]
    sigmal = np.float32(10.0)
    denom = np.float32(1.0/math.sqrt(6.2832*sigmal*sigmal))
    k = 0
    for i in range(xmin, xmax+1):
        if i >= 0 and i < nx and ncoeff > 0:
            d = np.float32((xcen - x[i])/sigmal)
            epow = np.float32(0.5*d*d)
            base = np.float32(math.exp(-epow)*denom) if epow < MAXEXP else np.float32(0.0)
            out[j0, k] += np.float32(base*contribution)
            out[j0, k] = np.float32(out[j0, k]/(1.0+contribution))
        k += 1


@njit(cache=True)
def _extract_row_c(x, fimage, invvar, ntrace, npoly, xcen, sigma, proftype,
                   reject, ncoeff, nband, ans, ia, p):
    """
    Port of idlspec2d ``extract_row`` (C) for one row.

    ``ans``, ``ia`` (the fit flags, wfixarr) and ``p`` (the Cholesky
    diagonal) are updated in place, as in C.  ``invvar`` is the working
    inverse variance (invvar*mask).  Returns ymod, partial and full
    rejection flags.
    """
    f32 = np.float32
    nx = x.shape[0]
    reject2 = reject[0]
    rejectflux = reject[1]
    reject1 = reject[2]
    tsigma = f32(30.0) if proftype >= 10 else f32(5.0)
    xmin, xmax = _find_xlimits(x, xcen, sigma, tsigma)
    tTrace = ncoeff*ntrace
    wPoly = npoly
    ma = tTrace + wPoly
    maxlen = 1
    for i in range(ntrace):
        ln = xmax[i]-xmin[i]+1
        if ln > maxlen:
            maxlen = ln
    aprofile = np.zeros((tTrace, maxlen), np.float32)
    # fillProfile
    for i in range(ntrace):
        j = i*ncoeff
        length = xmax[i]-xmin[i]+1
        if length > 0 and sigma[i] > 0.0:
            if proftype == 11:
                _profile(x, xcen[i], xmin[i], xmax[i], sigma[i], 1, 1, aprofile, j)
                if ncoeff > 1:
                    for m in range(length):
                        aprofile[j+1, m] = 0.0
                    _gauss_wings(x, xcen[i], xmin[i], xmax[i], f32(1.0), aprofile, j+1, ncoeff)
            else:
                pt = 1 if proftype == 10 else proftype
                _profile(x, xcen[i], xmin[i], xmax[i], sigma[i], ncoeff, pt, aprofile, j)
                if proftype == 10:
                    _gauss_wings(x, xcen[i], xmin[i], xmax[i], f32(0.025), aprofile, j, ncoeff)
    # fillPoly: Chebyshev polynomials over 0..nx-1
    apoly = np.zeros((max(wPoly, 1), nx), np.float32)
    if npoly > 0:
        x1 = f32(0.0)
        x2 = f32(nx-1)
        for i in range(nx):
            norm = f32((2.0*x[i] - (x1+x2))/(x2-x1))
            apoly[0, i] = 1.0
            if npoly > 1:
                apoly[1, i] = norm
            twox = f32(2.0*norm)
            for jj in range(2, npoly):
                apoly[jj, i] = f32(twox*apoly[jj-1, i] - apoly[jj-2, i])
    # CheckRowFibers
    partial = np.zeros(ntrace, np.int64)
    full = np.zeros(ntrace, np.int64)
    for i in range(ntrace):
        total = f32(0.0)
        m = 0
        for k in range(xmin[i], xmax[i]+1):
            if invvar[k] > 0.0:
                total = f32(total + aprofile[i*ncoeff, m])
            m += 1
        if total < reject1:
            partial[i] = 1
            for jj in range(ncoeff-1, 0, -1):
                l = jj + i*ncoeff
                if ia[l]:
                    ia[l] = 0
                    ans[l] = 0.0
        if total < rejectflux:
            full[i] = 1
        if total < reject2:
            l = i*ncoeff
            if ia[l]:
                ia[l] = 0
                ans[l] = 0.0
    # Subtract out the fixed variables
    ysub = fimage.copy()
    mfit = 0
    for i in range(ma):
        if ia[i]:
            mfit += 1
    if mfit != ma:
        l = 0
        for i in range(ntrace):
            for coeff in range(ncoeff):
                if not ia[l]:
                    k = 0
                    for jj in range(xmin[i], xmax[i]+1):
                        ysub[jj] = f32(ysub[jj] - ans[l]*aprofile[l, k])
                        k += 1
                l += 1
        # (C subtractPoly indexes y by the term number: kept as is)
        for i in range(wPoly):
            if not ia[tTrace+i]:
                for jj in range(nx):
                    ysub[i] = f32(ysub[i] - ans[tTrace+i]*apoly[i, jj])
    # fillCovar: upper triangle, band of nband following fibers
    covar = np.zeros((ma, ma), np.float32)
    beta = np.zeros(ma, np.float32)
    j = 0
    jStop = ncoeff
    mStop = (nband+1)*ncoeff
    for l in range(ntrace):
        if mStop > tTrace:
            mStop = tTrace
        for coeff in range(ncoeff):
            if ia[j]:
                k = 0
                for i in range(xmin[l], xmax[l]+1):
                    beta[j] = f32(beta[j] + ysub[i]*aprofile[j, k]*invvar[i])
                    k += 1
                for m in range(j, jStop):
                    if ia[m]:
                        k = 0
                        for i in range(xmin[l], xmax[l]+1):
                            covar[j, m] = f32(covar[j, m] + aprofile[m, k]*aprofile[j, k]*invvar[i])
                            k += 1
                # overlap with the polynomial
                for kk in range(wPoly):
                    m = tTrace + kk
                    if ia[m]:
                        n = 0
                        for i in range(xmin[l], xmax[l]+1):
                            covar[j, m] = f32(covar[j, m] + apoly[kk, i]*aprofile[j, n]*invvar[i])
                            n += 1
                # overlap with the next fibers
                m = jStop
                skip = 1
                while m < mStop:
                    for check in range(ncoeff):
                        if ia[m]:
                            k = 0
                            for i in range(xmin[l+skip], xmax[l]+1):
                                if k < maxlen:
                                    covar[j, m] = f32(covar[j, m] + aprofile[m, k]*aprofile[j, i-xmin[l]]*invvar[i])
                                k += 1
                        m += 1
                    skip += 1
            j += 1
        mStop += ncoeff
        jStop += ncoeff
    for l in range(wPoly):
        j = tTrace + l
        if ia[j]:
            for i in range(nx):
                beta[j] = f32(beta[j] + ysub[i]*apoly[l, i]*invvar[i])
            for kk in range(l, wPoly):
                m = tTrace + kk
                if ia[m]:
                    for i in range(nx):
                        covar[j, m] = f32(covar[j, m] + apoly[kk, i]*apoly[l, i]*invvar[i])
    # choldcRow: banded Cholesky
    bad = 0
    i = 0
    jStop = (nband+1)*ncoeff
    for l in range(ntrace):
        if bad < 0:
            break
        if jStop > tTrace:
            jStop = tTrace
        kStart = i - (nband+1)*ncoeff
        if kStart < -1:
            kStart = -1
        for coeff in range(ncoeff):
            if ia[i]:
                for jj in range(i, jStop):
                    if ia[jj]:
                        s = covar[i, jj]
                        for k in range(i-1, kStart, -1):
                            if ia[k]:
                                s = f32(s - covar[i, k]*covar[jj, k])
                        if i == jj:
                            if s <= 0.0:
                                bad = -i if i > 0 else -1
                                break
                            p[i] = f32(math.sqrt(s))
                        else:
                            covar[jj, i] = f32(s/p[i])
                if bad < 0:
                    break
                for jj in range(tTrace, tTrace+wPoly):
                    if ia[jj]:
                        s = covar[i, jj]
                        for k in range(i-1, kStart, -1):
                            if ia[k]:
                                s = f32(s - covar[i, k]*covar[jj, k])
                        covar[jj, i] = f32(s/p[i])
            i += 1
        jStop += ncoeff
    if bad == 0:
        for i in range(tTrace, tTrace+wPoly):
            if bad < 0:
                break
            if ia[i]:
                for jj in range(i, tTrace+wPoly):
                    if ia[jj]:
                        s = covar[i, jj]
                        for k in range(i-1, -1, -1):
                            if ia[k]:
                                s = f32(s - covar[i, k]*covar[jj, k])
                        if i == jj:
                            if s <= 0.0:
                                bad = -i
                                break
                            p[i] = f32(math.sqrt(s))
                        else:
                            covar[jj, i] = f32(s/p[i])
    if bad < 0:
        for jj in range(ma):
            p[jj] = 0.0
            ans[jj] = 0.0
    else:
        # cholslRow: forward and back substitution
        i = 0
        for jtr in range(ntrace):
            kStart = i - (nband+1)*ncoeff
            if kStart < -1:
                kStart = -1
            for coeff in range(ncoeff):
                if ia[i]:
                    s = beta[i]
                    for k in range(i-1, kStart, -1):
                        if ia[k]:
                            s = f32(s - covar[i, k]*ans[k])
                    ans[i] = f32(s/p[i])
                i += 1
        for i in range(tTrace, tTrace+wPoly):
            if ia[i]:
                s = beta[i]
                for k in range(i-1, -1, -1):
                    if ia[k]:
                        s = f32(s - covar[i, k]*ans[k])
                ans[i] = f32(s/p[i])
        for i in range(tTrace+wPoly-1, tTrace-1, -1):
            if ia[i]:
                s = ans[i]
                for k in range(i+1, tTrace+wPoly):
                    if ia[k]:
                        s = f32(s - covar[k, i]*ans[k])
                ans[i] = f32(s/p[i])
        i = tTrace-1
        kStart = tTrace
        for jtr in range(ntrace-1, -1, -1):
            if jtr < ntrace-(nband+1):
                kStart -= ncoeff
            for coeff in range(ncoeff):
                if ia[i]:
                    s = ans[i]
                    for k in range(i+1, kStart):
                        if ia[k]:
                            s = f32(s - covar[k, i]*ans[k])
                    for k in range(tTrace, tTrace+wPoly):
                        if ia[k]:
                            s = f32(s - covar[k, i]*ans[k])
                    ans[i] = f32(s/p[i])
                i -= 1
    # The model: background first, then the profiles
    ymod = np.zeros(nx, np.float32)
    for kk in range(wPoly):
        for i in range(nx):
            ymod[i] = f32(ymod[i] + ans[tTrace+kk]*apoly[kk, i])
    l = 0
    for jtr in range(ntrace):
        for coeff in range(ncoeff):
            k = 0
            for i in range(xmin[jtr], xmax[jtr]+1):
                ymod[i] = f32(ymod[i] + ans[l]*aprofile[l, k])
                k += 1
            l += 1
    return ymod, partial, full


def _extract_row(fimage, invvar, xcen, sigma, mask, proftype=1, wfixed=(1,),
                 npoly=5, maxiter=10, highrej=15.0, lowrej=20.0, relative=False,
                 reject=(0.2, 0.6, 0.6), nband=1):
    """
    Fit one row with rejection (IDL ``ap_extract_row``).

    Repeats the C fit, each time masking the worst pixel of every group of
    adjacent outliers, until no outliers are left or ``maxiter`` is reached.

    Returns
    -------
    ans, p : numpy arrays
        Parameters and Cholesky diagonal (variance = 1/p**2 for flux terms).
    ymodel : numpy array
        The model of the row.
    fullreject : numpy array
        1 for traces with too little unmasked profile (FULLREJECT).
    mask : numpy array
        The updated pixel mask (1 good, 0 rejected).
    """
    ntrace = len(xcen)
    nx = len(fimage)
    ncoeff = len(wfixed)
    ma = ntrace*ncoeff + npoly
    x = np.arange(nx, dtype=np.float32)
    fimage = np.asarray(fimage, dtype=np.float32)
    invvar = np.asarray(invvar, dtype=np.float32)
    xcen = np.asarray(xcen, dtype=np.float32)
    sigma = np.asarray(sigma, dtype=np.float32)
    if sigma.size != ntrace:
        sigma = np.zeros(ntrace, np.float32) + sigma.ravel()[0]
    mask = np.asarray(mask).astype(np.uint8).copy()
    reject = np.asarray(reject, dtype=np.float32)
    ans = np.zeros(ma, np.float32)
    p = np.zeros(ma, np.float32)
    ymodel = np.zeros(nx, np.float32)
    full = np.zeros(ntrace, np.int64)
    # 1. Nothing to fit
    if np.sum((invvar > 0) & (mask != 0)) == 0:
        return ans, p, ymodel, full, mask
    # 2. Which parameters are fit (wfixarr, which the C code updates)
    ia = np.ones(ma, np.int64)
    for i in range(ncoeff):
        ia[np.arange(ntrace)*ncoeff+i] = wfixed[i]
    # 3. Fit, reject, repeat
    niter = 0
    finished = False
    with np.errstate(invalid='ignore', divide='ignore'):
        while not finished:
            workinvvar = (invvar*mask).astype(np.float32)
            ymodel, partial, full = _extract_row_c(x, fimage, workinvvar, ntrace, npoly,
                                                   xcen, sigma, int(proftype), reject,
                                                   ncoeff, int(nband), ans, ia, p)
            diffs = ((fimage-ymodel)*np.sqrt(workinvvar)).astype(np.float32)
            chisq = np.sum(diffs*diffs, dtype=np.float32)
            errscale = np.float32(1.0)
            if relative:
                errscale = np.float32(np.sqrt(max(chisq/np.sum(mask), 1.0)))
            finished = True
            # Reject the worst pixel of each group of adjacent outliers
            # (high outliers count at highrej, low ones at lowrej sigma)
            goodi = np.where(workinvvar > 0)[0]
            if len(goodi) > 0:
                indchi = diffs[goodi]/np.float32(highrej*errscale)
                neg = indchi < 0
                indchi[neg] = -indchi[neg]*np.float32(highrej)/np.float32(lowrej)
                badcandidate = np.where(indchi > 1.0)[0]
                badct = len(badcandidate)
                if badct > 0:
                    finished = False
                    padbad = np.concatenate(([-2], badcandidate, [nx+2]))
                    startgroup = np.where(padbad[1:badct+1]-padbad[0:badct] > 1)[0]
                    endgroup = np.where(padbad[2:badct+2]-padbad[1:badct+1] > 1)[0]
                    for sg, eg in zip(startgroup, endgroup):
                        # As idlspec2d: the max is taken over indchi[sg:eg]
                        # (positions in the candidate list, not the
                        # candidates themselves); kept for identical results.
                        worst = int(np.argmax(indchi[sg:eg+1]))
                        mask[goodi[badcandidate[worst+sg]]] = 0
            niter += 1
            if niter == maxiter:
                finished = True
    return ans, p, ymodel, full, mask


def gaussfit_extract(chip, xsol, sigma, proftype=1, wfixed=(1,), npoly=0,
                     highrej=7, lowrej=10, maxiter=20, reject=(0.1, 0.6, 0.6),
                     relative=True, nband=1, verbose=False, goodmask=None,
                     return_ans=False):
    """
    Extraction by fitting Gaussian(-like) profiles to every column
    (extraction type 3; ``ap_extract_image`` + idlspec2d ``extract_row``).

    In each column (detector x = 4..2040) all traces are fit at once:
    one amplitude per trace (and a width term if ``wfixed=[1,1]``) plus an
    ``npoly`` Chebyshev background, with outlier rejection.  The profile
    centres and widths come from the TRACESET and WIDTHSET of the apPSF.

    Parameters
    ----------
    chip : dict
        ``flux``, ``err`` and ``mask`` images [ny, nx].
    xsol : numpy array
        Trace centres [nx, ntrace] (:func:`traceset2xy` of the TRACESET).
    sigma : numpy array
        Profile widths [nx, ntrace] (:func:`traceset2xy` of the WIDTHSET).
    proftype : int, optional
        idlspec2d profile type (WIDTHSET PROFTYPE; 1 Gaussian, 3 for
        IDL-built apPSF files).  Default 1.
    wfixed : list, optional
        Terms fit per trace: [1] amplitude only, [1,1] also the width.
    npoly : int, optional
        Number of background terms.  Default 0.
    highrej, lowrej : float, optional
        Rejection thresholds (sigma) for high and low outliers.
    maxiter : int, optional
        Maximum rejection iterations per column.  Default 20.
    reject : list, optional
        Profile-area thresholds [drop trace, flag FULLREJECT, drop width
        term].  Default [0.1, 0.6, 0.6] as ap2dproc.
    relative : bool, optional
        Scale the rejection threshold by the reduced chi.  Default True.
    goodmask : numpy array, optional
        Good-pixel mask [ny, nx] (1 good, 0 bad) to use instead of the one
        made from ``chip['mask']`` (the IDL ``mask=`` argument).  IDL
        ``apmkpsf`` passes ``1-(mask eq 1 or mask eq 8)``.
    return_ans : bool, optional
        Also return the fit coefficients of every column (IDL
        ``ansimage``).  Default False.

    Returns
    -------
    outstr : dict
        ``flux``, ``err`` (BADERR where bad) and ``mask`` (0 good, 1 bad),
        each [nx, ntrace]; reference pixel columns (0-3, 2040-2047) bad.
    model : numpy array
        The 2D model image [ny, nx].
    ansimage : numpy array
        Only with ``return_ans``: the coefficients [ntrace*ncoeff + npoly,
        nx] of each column, trace ``i``'s terms at ``i*ncoeff ...``; zero
        for the columns that are not fit.  :func:`~apogee_drp.apred.cal.
        psfwidth.fit_flat_width` uses the width terms.

    Examples
    --------
    >>> xsol = traceset2xy(psfcal['traceset'])
    >>> sigma = traceset2xy(psfcal['widthset'])
    >>> out, model = gaussfit_extract(chip, xsol, sigma, proftype=3)
    """
    if proftype in (5, 12) or proftype > 12:
        # 5 uses a static look-up table, 12 extra arguments: never used by APOGEE
        raise NotImplementedError('proftype %d is not supported' % proftype)
    flux = np.asarray(chip['flux'], dtype=np.float32)
    err = np.asarray(chip['err'], dtype=np.float32)
    ny, ncol = flux.shape
    # 1. Inverse variance and the good-pixel mask (bad, saturated and
    #    unfixable pixels are masked: bits 1, 4 and 8)
    with np.errstate(divide='ignore'):
        ivar = (np.float32(1.0)/err**2).astype(np.float32)
    if goodmask is None:
        m = np.asarray(chip['mask']).astype(np.int64)
        mask = (1 - (((m & 1) == 1) | ((m & 4) == 4) | ((m & 8) == 8))).astype(np.uint8)
    else:
        mask = np.asarray(goodmask).astype(np.uint8).copy()
    xsol = np.asarray(xsol, dtype=np.float32)
    sigma = np.asarray(sigma, dtype=np.float32)
    ntrace = xsol.shape[1]
    ncoeff = len(wfixed)
    outflux = np.zeros((ncol, ntrace), np.float32)
    finv = np.zeros((ncol, ntrace), np.float32)
    model = np.zeros((ny, ncol), np.float32)
    ansimage = np.zeros((ntrace*ncoeff + npoly, ncol), np.float32) if return_ans else None
    # 2. Fit each column; the reference-pixel columns are not fit
    for cur in range(ncol):
        if not (ncol == 2048 and 4 <= cur <= 2040):
            continue
        sig = sigma[cur] if sigma.ndim == 2 else sigma
        ans, p, ymod, full, mrow = _extract_row(flux[:, cur], ivar[:, cur], xsol[cur], sig,
                                                mask[:, cur], proftype=proftype, wfixed=wfixed,
                                                npoly=npoly, maxiter=maxiter, highrej=highrej,
                                                lowrej=lowrej, relative=relative,
                                                reject=reject, nband=nband)
        mask[:, cur] = mrow
        model[:, cur] = ymod
        if return_ans:
            ansimage[:, cur] = ans
        # 3. Flux and inverse variance of each trace (idlspec2d calcflux)
        itr = np.arange(ntrace)*ncoeff
        fl = ans[itr].copy()
        if proftype < 11:
            if ncoeff >= 2:
                fl = fl + ans[itr+1]
            if 4 <= proftype <= 7 and ncoeff >= 3:
                fl = fl + ans[itr+2]
        fi = (p[itr]*p[itr]).astype(np.float32)
        bad = ~np.isfinite(fl) | ~np.isfinite(fi) | (full == 1)
        fl[bad] = 0.0
        fi[bad] = 0.0
        outflux[cur] = fl
        finv[cur] = fi
    # 4. Output: err from the inverse variance, mask 1 where it is 0,
    #    reference-pixel columns bad
    outerr = (1/np.sqrt(np.maximum(finv.astype(np.float64), 1e-12))).astype(np.float32)
    outmask = (finv == 0).astype(np.int16)
    outflux[0:4] = 0
    outflux[2040:2048] = 0
    outerr[0:4] = BADERR
    outerr[2040:2048] = BADERR
    outmask[0:4] = 1
    outmask[2040:2048] = 1
    if return_ans:
        return {'flux': outflux, 'err': outerr, 'mask': outmask}, model, ansimage
    return {'flux': outflux, 'err': outerr, 'mask': outmask}, model


# ---------------------------------------------------------------------------
# 7. Trace recentering shifts
# ---------------------------------------------------------------------------

def _idl_median(a):
    """ IDL MEDIAN of a 1D array: upper middle value for even counts."""
    s = np.sort(np.asarray(a).ravel())
    return s[len(s)//2]


def _c_correlate(x, y, lags):
    """ IDL C_CORRELATE(x, y, lag)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    dx = x - x.mean()
    dy = y - y.mean()
    norm = np.sqrt(np.sum(dx**2)*np.sum(dy**2))
    out = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        lag = int(lag)
        if lag >= 0:
            out[i] = np.sum(dx[0:n-lag]*dy[lag:n])
        else:
            out[i] = np.sum(dy[0:n+lag]*dx[-lag:n])
    return out/norm


def recenter_fit_shift(im, tracestr, ichip, silent=True):
    """
    Constant trace shift measured from the image (``ap2dproc /recenterfit``).

    The median spatial profile over 101 columns (around x=1536 on chip a,
    whose left side is poor, else x=1024) is cross-correlated with a model
    of unit-width Gaussians at the trace positions; the lag of the
    correlation peak (Gaussian fit, as IDL mpfitpeak) is the shift.

    Parameters
    ----------
    im : numpy array
        The chip's flux image [ny, nx].
    tracestr : numpy record array
        TRACE table of the apPSF file (``coef``).
    ichip : int
        Chip index (0 = a).

    Returns
    -------
    xshift : float
        Shift in rows to ADD to the traces.  0 if no fiber signal is seen.

    Examples
    --------
    >>> xshift = recenter_fit_shift(chip['flux'], psfcal['trace'], 1)
    """
    from scipy.optimize import curve_fit
    im = np.asarray(im, dtype=np.float32)
    npix = im.shape[1]
    # 1. Median profile across the dispersion around the chosen column
    xmid = npix*0.75 if ichip == 0 else npix*0.5
    c0 = int(xmid-50)
    medspec = np.median(im[:, c0:int(xmid+50)+1], axis=1).astype(np.float32)
    gdpix = np.where(medspec > 0.5*np.max(medspec))[0]
    if len(gdpix) <= 20:
        # probably a dark processed as an object or flat
        if not silent:
            print('No signal was seen on any fibers for chip ', ichip)
        return 0.0
    # 2. Model profile: Gaussians of the median height and width 1 at the
    #    trace positions in that column
    medht = max(_idl_median(medspec[gdpix]), np.float32(0.5*np.max(medspec)))
    yfib = np.array([_poly_idl(np.float32(xmid), c) for c in tracestr['coef']], dtype=np.float32)
    ny = im.shape[0]   # IDL uses npix (both are 2048)
    x = np.arange(ny, dtype=np.float32)
    temp = np.zeros(ny, np.float32)
    for yf in yfib:
        temp += np.float32(medht)*np.exp(-0.5*((x-yf)/np.float32(1.0))**2).astype(np.float32)
    mask1d = (medspec > 0.5*np.max(medspec)).astype(np.float32)
    # 3. Cross-correlation over lags -4..4 and Gaussian fit of the peak
    lag = np.arange(9, dtype=np.float32)-4
    xc = _c_correlate(temp, medspec*mask1d, lag)
    bestind = int(np.argmax(xc))
    fitlo = max(bestind-2, 0)
    fithi = min(bestind+2, len(lag)-1)   # IDL caps at 20, beyond the 9 lags
    lx, ly = lag[fitlo:fithi+1].astype(float), xc[fitlo:fithi+1]
    est = [xc[bestind], lag[bestind], 1.0, _idl_median(xc)]
    if len(lx) < 4:
        return float(lag[bestind])
    def gauss4(x, a0, a1, a2, a3):
        return a0*np.exp(-0.5*((x-a1)/a2)**2) + a3
    try:
        par, _ = curve_fit(gauss4, lx, ly, p0=est, maxfev=2000)
        xshift = float(par[1])
    except Exception:
        xshift = float(lag[bestind])
    if not silent:
        print('Recentering shift = %.3f' % xshift)
    return xshift


def recenter_history(head, leadstr, recenterfit, recenterln2, xshift):
    """ Add the trace-shift HISTORY line to an output header, as IDL ap2dproc."""
    if recenterfit and not recenterln2:
        head['HISTORY'] = leadstr+' /RECENTERFIT set, shifting traces by %0.3f' % xshift
    if recenterln2:
        head['HISTORY'] = leadstr+' /RECENTERLN2 set, shifting traces by %0.3f' % xshift


def recenter_ln2_shift(psf_header, im_header, silent=True):
    """
    Constant trace shift from the LN2LEVEL header values (``/recenterln2``).

    The LN2 level slightly warps the instrument; a higher level moves the
    traces down by 0.0117597 rows per unit (fit from the green chip,
    check_traceshift.pro).

    Parameters
    ----------
    psf_header, im_header : astropy Header
        Primary headers of the PSF exposure and of the frame.

    Returns
    -------
    xshift : float or None
        Shift in rows to ADD to the traces; None if a header lacks LN2LEVEL.

    Examples
    --------
    >>> xshift = recenter_ln2_shift(psfcal['header'], chip['header'])
    """
    ln2_psf = psf_header.get('LN2LEVEL')
    ln2_im = im_header.get('LN2LEVEL')
    if ln2_psf is None or ln2_im is None:
        if not silent:
            if ln2_psf is None:
                print('Do NOT have header LN2LEVEL for PSF exposure')
            if ln2_im is None:
                print('Do NOT have header LN2LEVEL for this exposure')
            print('CANNOT calculate fiber shift from LN2LEVEL in headers')
        return None
    xshift = (ln2_im - ln2_psf)*(-0.0117597)
    if not silent:
        print('Recentering shift = %.3f' % xshift)
    return xshift
