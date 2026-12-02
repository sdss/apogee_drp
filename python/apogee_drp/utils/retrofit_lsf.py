"""Add a row-matched "LSF TABLE" HDU to an existing (e.g. DR17) apStar file.

Older apStar files were written before rv.visitcomb() built LSF tables. Their
contributing apVisit files still carry the native per-chip LSF coefficients in
HDU 10, so the same table can be derived after the fact with
``resampled_lsf.build_apstar_lsf_table``, the routine the pipeline now calls.

The coaddition weights are reconstructed from the apStar itself. For N>1 the
individual-visit rows (2..N+1) hold ``stack.flux*stack.cont`` and
``stack.err*stack.cont`` after the persistence/skyline/MTPFLUX error inflation.
The per-visit continuum ``stack.cont`` is recomputed from the flux row exactly
as visitcomb does (501-pixel median then 100-pixel Gaussian, per chip), giving
the normalized errors and hence the pixel weights. The global row weights use
visitcomb's 100-pixel median-filtered errors with the SIG_SKYLINE boost.
Because the bad-pixel replacement inside visitcomb is not repeated, the
continuum and so the weights are approximate; the LSF depends on the weights
only through the slowly varying mix of visits, so this is a small effect.

The visit Doppler shift used for resampling is VRELn when present. DR17
apStar headers have no VRELn; their VRADn keywords (despite the comment) hold
the Doppler shift itself, not the barycentric velocity: a Doppler rerun gives
VREL equal to DR17 VRADn to 1e-6 km/s while VHELIO = VREL + BC matches.
"""

from pathlib import Path
from types import SimpleNamespace
import urllib.request

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, median_filter

from .resampled_lsf import build_apstar_lsf_table, inverse_variance_weights

SAS = "https://data.sdss.org/sas"
SIG_SKYLINE = 2**12  # APOGEE PIXMASK bit 12
# DR17 HDU10 LSFs have more structure than the native refits; freeing all
# degree-4 GH5 fields (49 parameters) cuts the worst held-out kernel error from
# ~4.5% to ~2.7% of peak (green chip) at the cost of 12 more coefficients.
RETROFIT_OPTIONS = dict(degree=4, horder=5, polynomial_degrees=None)


def apstar_wave(header):
    n = int(header["NAXIS1"])
    return 10 ** (header["CRVAL1"] + (np.arange(n) + 1 - header.get("CRPIX1", 1)) * header["CDELT1"])


def visit_shifts(header):
    """Observed-frame Doppler shift (km/s) applied to each visit in visitcomb."""
    nvisit = int(header["NVISITS"])
    out = np.full(nvisit, np.nan)
    for i in range(1, nvisit + 1):
        if f"VREL{i}" in header:
            v = header[f"VREL{i}"]
        elif f"VRAD{i}" in header:
            v = header[f"VRAD{i}"]  # DR17: VRADn is the observed Doppler shift
        else:
            v = np.nan
        try:
            out[i - 1] = float(v)
        except (TypeError, ValueError):
            out[i - 1] = np.nan
    return out


def _runs(mask):
    """Contiguous True runs as (start, stop) pairs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def visit_continuum(flux, covered):
    """visitcomb's per-chip continuum: median_filter(501) then gaussian(100)."""
    cont = np.zeros_like(flux)
    for lo, hi in _runs(covered):
        cont[lo:hi] = gaussian_filter(median_filter(flux[lo:hi], [501], mode="reflect"), 100)
    return cont


def reconstruct_weights(flux, err, bitmask, nvisit=None):
    """Return (pixel_weights, global_weights) shaped (nvisit, nwave).

    DR17 one-visit apStars carry an extra empty flux row; only row 0 is used.
    """
    nrow, nwave = flux.shape
    if nrow == 1 or nvisit == 1:
        good = np.isfinite(err[0]) & (err[0] > 0)
        return good[None, :].astype(float), None
    nvisit = nrow - 2
    norm_err = np.zeros((nvisit, nwave))
    for i in range(nvisit):
        f, e = flux[2 + i], err[2 + i]
        covered = np.isfinite(f) & np.isfinite(e) & (e > 0)
        cont = visit_continuum(np.where(covered, f, 0.0), covered)
        ok = covered & (cont > 0)
        norm_err[i, ok] = e[ok] / cont[ok]
    pixel = inverse_variance_weights(norm_err)
    newerr = median_filter(norm_err, [1, 100], mode="reflect")
    sky = (bitmask[2:] & SIG_SKYLINE) > 0
    newerr[sky] *= np.sqrt(100)
    newerr[norm_err == 0] = 0.0  # uncovered pixels carry no weight
    glob = inverse_variance_weights(newerr)
    return pixel, glob


def visit_url(apstar_header, sfile, release="dr17", telescope=None):
    """SAS URL of an apVisit listed in a DR17 apStar header (apo25m/lco25m)."""
    tel = (telescope or apstar_header.get("TELESCOP", "apo25m")).strip()
    field = apstar_header["FIELD"].strip()
    parts = Path(sfile).stem.split("-")  # a[ps]Visit-dr17-PLATE-MJD-FIBER
    plate, mjd = parts[2], parts[3]
    return (f"{SAS}/{release}/apogee/spectro/redux/{release}/visit/"
            f"{tel}/{field}/{plate}/{mjd}/{sfile}")


def fetch(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def retrofit_apstar_lsf(apstar_file, visit_dir, output=None, *, download=True,
                        release="dr17", telescope=None, options=None):
    """Write a copy of ``apstar_file`` with an "LSF TABLE" HDU appended.

    ``visit_dir`` holds (or receives) the contributing apVisit files. Returns
    the output path and the astropy Table.
    """
    apstar_file = Path(apstar_file)
    output = Path(output) if output else apstar_file.with_name(apstar_file.stem + "-lsf.fits")
    with fits.open(apstar_file) as h:
        hdr = h[0].header.copy()
        whdr = h[1].header.copy()
        flux = np.atleast_2d(h[1].data).astype(float)
        err = np.atleast_2d(h[2].data).astype(float)
        mask = np.atleast_2d(h[3].data).astype(np.int64)
        hdus = [x.copy() for x in h]
    if "LSF TABLE" in [x.name for x in hdus]:
        raise ValueError(f"{apstar_file} already has an LSF TABLE")
    nvisit = int(hdr["NVISITS"])
    sfiles = [hdr[f"SFILE{i+1}"].strip() for i in range(nvisit)]
    visitfiles = []
    for s in sfiles:
        path = Path(visit_dir) / s
        if download:
            fetch(visit_url(hdr, s, release, telescope), path)
        visitfiles.append(str(path))
    vrel = visit_shifts(hdr)
    pixel, glob = reconstruct_weights(flux, err, mask, nvisit)
    if nvisit == 1:
        flux = flux[:1]  # DR17 one-visit files have an extra, empty row
    elif flux.shape[0] != nvisit + 2:
        raise ValueError("apStar flux rows do not match NVISITS")
    # Visits without a shift or without any weight are treated as rejected.
    vrel = np.where(pixel.sum(axis=1) > 0, vrel, np.nan) if nvisit > 1 else vrel
    header = hdr.copy()
    for k in ("CRVAL1", "CDELT1", "CRPIX1"):
        header[k] = whdr.get(k, 1)
    target = SimpleNamespace(header=header, wave=apstar_wave(whdr), flux=flux)
    if options is not None:
        attempts = [("USER", options)]
    else:
        # The freer fit occasionally fails to converge or goes nonpositive on
        # archival LSFs; fall back to progressively simpler polynomial models.
        attempts = [("FULL-DEG4", RETROFIT_OPTIONS), ("PIPELINE", None),
                    ("DEG2-H4", dict(degree=2, horder=4, polynomial_degrees=None)),
                    ("DEG1-H4", dict(degree=1, horder=4, polynomial_degrees=None))]
    for i, (used, opts) in enumerate(attempts):
        try:
            table = build_apstar_lsf_table(target, visitfiles, pixel, global_weights=glob,
                                           vrel=vrel, options=opts)
            break
        except (RuntimeError, ValueError):
            if i == len(attempts) - 1:
                raise
    lsfhdu = fits.table_to_hdu(table)
    lsfhdu.header["EXTNAME"] = "LSF TABLE"
    lsfhdu.header["LSFSRC"] = ("RETROFIT", "Built after the fact from apVisit HDU10")
    lsfhdu.header["LSFWGT"] = ("RECONSTRUCTED", "Weights rebuilt from apStar visit rows")
    lsfhdu.header["LSFOPTS"] = (used, "Polynomial model used (fallbacks: PIPELINE, DEG2-H4, DEG1-H4)")
    hdus[0].header["LSFMODE"] = ("GLOBAL-GH", "Per-flux-row LSFs in LSF TABLE HDU")
    hdus[0].header["LSFVER"] = 1
    hdus[0].header["LSFRETRO"] = (True, "LSF TABLE added by retrofit_apstar_lsf")
    fits.HDUList(hdus + [lsfhdu]).writeto(output, overwrite=True, checksum=True)
    return output, table


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("apstar", nargs="+")
    p.add_argument("--visit-dir", required=True)
    p.add_argument("--outdir")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--telescope", default=None, help="apo25m or lco25m (DR17 headers lack it)")
    a = p.parse_args(argv)
    for f in a.apstar:
        out = None
        if a.outdir:
            out = Path(a.outdir) / (Path(f).stem + "-lsf.fits")
        try:
            path, table = retrofit_apstar_lsf(f, a.visit_dir, out, download=not a.no_download,
                                               telescope=a.telescope)
            print(path, list(table["STATUS"]), np.round(np.asarray(table["MAXERR"]), 4).tolist())
        except Exception as exc:  # keep going over a sample
            print(f, "FAILED", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
