"""Rerun Doppler RVs and visit combination (rv.dorv + rv.visitcomb) on public DR17 files.

apogee_drp normally finds visits through the SDSS-V database and sdss_access
paths. For older data this module reads a local mirror of the public DR17 SAS
layout instead::

    <dr17_root>/stars/<telescope>/<field>/a[ps]Star-dr17-<obj>.fits
    <dr17_root>/visit/<telescope>/<field>/<plate>/<mjd>/a[ps]Visit-dr17-<plate>-<mjd>-<fiber>.fits

(files are downloaded from the SAS on demand). The visit list is taken from
the DR17 apStar header, so the new apStar combines exactly the same visits.
Doppler is rerun on those visits, the same per-visit QA as rv.doppler_rv is
applied (RV_REJECT/RV_SUSPECT), and visitcomb writes a new apStar with the
row-matched "LSF TABLE" HDU. The DR17 visits carry classic native LSF
coefficients in HDU 10, which visitcomb propagates through the resampling.

Outputs go to <out_root>/stars/<telescope>/<field>/apStar-dr17lsf-<obj>-<starver>.fits
(starver = last visit MJD)
with an unversioned symlink, like the pipeline.
"""

import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, Column

from ..utils import apload, bitmask
from ..utils.retrofit_lsf import fetch, SAS, RETROFIT_OPTIONS
from . import rv

PREFIX = {"apo25m": "ap", "lco25m": "as"}


class DR17Load:
    """Minimal stand-in for apload.ApLoad over a local DR17 SAS mirror."""

    def __init__(self, dr17_root, out_root, telescope="apo25m", field=None,
                 apred="dr17lsf", download=True):
        self.root = Path(dr17_root)
        self.out_root = Path(out_root)
        self.telescope = telescope
        self.field = field
        self.apred = apred
        self.download = download
        self.prefix = PREFIX[telescope]

    def _visit_rel(self, plate, mjd, fiber, field=None):
        field = field or self.field
        name = f"{self.prefix}Visit-dr17-{int(plate)}-{int(mjd)}-{int(fiber):03d}.fits"
        return f"visit/{self.telescope}/{field}/{int(plate)}/{int(mjd)}/{name}"

    def visit_path(self, plate, mjd, fiber, field=None):
        rel = self._visit_rel(plate, mjd, fiber, field)
        path = self.root / rel
        if self.download:
            fetch(f"{SAS}/dr17/apogee/spectro/redux/dr17/{rel}", path)
        return str(path)

    def star_path(self, obj, field=None):
        field = field or self.field
        rel = f"stars/{self.telescope}/{field}/{self.prefix}Star-dr17-{obj}.fits"
        path = self.root / rel
        if self.download:
            fetch(f"{SAS}/dr17/apogee/spectro/redux/dr17/{rel}", path)
        return str(path)

    # --- the subset of the ApLoad interface used by rv.dorv / rv.visitcomb ---
    def filename(self, root, plate=None, mjd=None, fiber=None, field=None, obj=None, **kw):
        if root == "Visit":
            return self.visit_path(plate, mjd, fiber, field)
        if root == "Star":
            return str(self.out_root / "stars" / self.telescope / (field or self.field)
                       / f"apStar-{self.apred}-{obj}.fits")
        raise ValueError(f"DR17Load does not provide {root}")

    allfile = filename

    def apVisit(self, plate, mjd, fiber, load=False, field=None):
        path = self.visit_path(plate, mjd, fiber, field)
        with fits.open(path) as h:
            return apload.ApSpec(h[1].data, header=h[0].header, err=h[2].data,
                                 bitmask=h[3].data, wave=h[4].data, sky=h[5].data,
                                 skyerr=h[6].data, telluric=h[7].data, telerr=h[8].data)


def _starvisits(dr17_star_file, load):
    """Visit table (rv.visitcomb columns) for the visits combined in DR17."""
    hdr = fits.getheader(dr17_star_file, 0)
    nvisit = int(hdr["NVISITS"])
    obj = hdr["OBJID"].strip()
    rows = []
    for i in range(1, nvisit + 1):
        sfile = hdr[f"SFILE{i}"].strip()
        _, _, plate, mjd, fiber = Path(sfile).stem.split("-")
        vpath = load.visit_path(plate, mjd, fiber)
        vh = fits.getheader(vpath, 0)
        rows.append(dict(
            apogee_id=obj, telescope=load.telescope, apred_vers=load.apred,
            field=load.field, plate=str(int(plate)), mjd=int(mjd), fiberid=int(fiber),
            file=os.path.basename(vpath), dateobs=vh.get("DATE-OBS", ""),
            jd=float(vh.get("JD-MID", np.nan)), exptime=float(vh.get("EXPTIME", np.nan)),
            snr=float(vh.get("SNR", 0.0)), survey=str(vh.get("SURVEY", "apogee2")),
            visitflag=np.uint64(int(vh.get("STARFLAG", 0))),
            ra=float(hdr.get("RA", vh.get("RA"))), dec=float(hdr.get("DEC", vh.get("DEC"))),
            glon=float(hdr.get("GLON", np.nan)), glat=float(hdr.get("GLAT", np.nan)),
            jmag=float(hdr.get("J", np.nan)), jerr=float(hdr.get("J_ERR", np.nan)),
            hmag=float(hdr.get("H", np.nan)), herr=float(hdr.get("H_ERR", np.nan)),
            kmag=float(hdr.get("K", np.nan)), kerr=float(hdr.get("K_ERR", np.nan)),
            src_h=str(hdr.get("SRC_H", "")),
            apogee_target1=int(vh.get("TARG1", 0)), apogee_target2=int(vh.get("TARG2", 0)),
            apogee_target3=int(vh.get("TARG3", 0)), apogee_target4=0,
        ))
    t = Table(rows)
    # SDSS-V / Gaia columns that visitcomb copies into the header
    for c in ["sdss_id", "catalogid", "sdssv_apogee_target0", "gaia_sourceid"]:
        t[c] = np.zeros(len(t), np.int64)
    for c in ["firstcarton", "cadence", "program", "category", "gaia_release"]:
        t[c] = ""
    for c in ["gaia_plx", "gaia_plx_error", "gaia_pmra", "gaia_pmra_error", "gaia_pmdec",
              "gaia_pmdec_error", "gaia_gmag", "gaia_gerr", "gaia_bpmag", "gaia_bperr",
              "gaia_rpmag", "gaia_rperr"]:
        t[c] = np.nan
    for c in ["vrel", "vrelerr", "vrad", "bc", "chisq", "rv_teff", "rv_tefferr", "rv_logg",
              "rv_loggerr", "rv_feh", "rv_feherr", "xcorr_vrel", "xcorr_vrelerr", "xcorr_vrad",
              "rv_ccpfwhm", "rv_autofwhm"]:
        t[c] = np.nan
    t["n_components"] = -1
    t["visitflags"] = np.array([" " * 200] * len(t))
    t.add_column(Column(name="rvtab", dtype=object, length=len(t)))
    return t, obj


def rerun_star(obj, telescope, field, dr17_root, out_root, *, starver=None,
               fit_lsf=True, lsf_options=None, clobber=False, logger=None):
    """Rerun Doppler + visitcomb for one DR17 star; return the written apStar path."""
    from dlnpyutils import utils as dln
    logger = logger or dln.basiclogger()
    os.environ.setdefault("MWM_ROOT", str(Path(out_root).resolve()))
    os.environ.setdefault("APOGEE_DRP_VER", "dr17lsf")
    load = DR17Load(dr17_root, out_root, telescope=telescope, field=field)
    starvisits, obj = _starvisits(load.star_path(obj), load)
    if starver is None:  # pipeline convention: last visit MJD
        starver = str(int(np.max(starvisits["mjd"])))
    starmask = bitmask.StarBitMask()
    outdir = Path(load.filename("Star", obj=obj)).parent
    (outdir / "plots").mkdir(parents=True, exist_ok=True)

    starvisits["visitflag"] |= starmask.getval("RV_FAIL")
    out = rv.dorv(starvisits, starver, obj=obj, telescope=telescope, apred=load.apred,
                  clobber=clobber, logger=logger, load=load)
    if out is None:
        raise RuntimeError("Doppler failed")
    dopsumstr, dopvisitstr, gaussout = out
    good = []
    for v, g in zip(dopvisitstr, gaussout):
        k = np.flatnonzero(starvisits["file"] == os.path.basename(v["filename"]))
        if not len(k):
            continue
        k = k[0]
        good.append(k)
        starvisits["visitflag"][k] &= ~starmask.getval("RV_FAIL")
        for col, key in [("vrel", "vrel"), ("vrelerr", "vrelerr"), ("vrad", "vhelio"),
                         ("xcorr_vrel", "xcorr_vrel"), ("xcorr_vrelerr", "xcorr_vrelerr"),
                         ("xcorr_vrad", "xcorr_vhelio"), ("bc", "bc"), ("rv_ccpfwhm", "ccpfwhm"),
                         ("rv_autofwhm", "autofwhm"), ("chisq", "chisq"), ("rv_teff", "teff"),
                         ("rv_tefferr", "tefferr"), ("rv_logg", "logg"), ("rv_loggerr", "loggerr"),
                         ("rv_feh", "feh"), ("rv_feherr", "feherr")]:
            # field names differ slightly between Doppler versions
            if key in v.dtype.names:
                starvisits[col][k] = v[key]
        starvisits["n_components"][k] = 0 if g is None else g["N_components"]
        if starvisits["n_components"][k] > 1:
            starvisits["visitflag"][k] |= starmask.getval("MULTIPLE_SUSPECT")
        starvisits["rvtab"][k] = v
        bd_diff = (20 if starvisits["rv_logg"][k] > 3.8 else 10) if starvisits["rv_teff"][k] < 6000 else 50
        dv = abs(starvisits["vrad"][k] - starvisits["xcorr_vrad"][k])
        if dv > bd_diff:
            starvisits["visitflag"][k] |= starmask.getval("RV_REJECT")
        elif not np.isclose(starvisits["vrad"][k], starvisits["xcorr_vrad"][k]):
            starvisits["visitflag"][k] |= starmask.getval("RV_SUSPECT")
    good = np.array(good, int)
    if len(good):
        good = good[(starvisits["visitflag"][good] & starmask.getval("RV_REJECT")) == 0]
    if not len(good):
        raise RuntimeError("No visits with good RVs")
    # Same LSF model as the retrofit (full degree-4 GH5) unless overridden;
    # fall back to the pipeline default if that fit does not converge.
    opts = RETROFIT_OPTIONS if lsf_options is None else lsf_options
    try:
        apstar = rv.visitcomb(starvisits[good], starver, load=load, apred=load.apred,
                              telescope=telescope, logger=logger, fit_lsf=fit_lsf,
                              lsf_options=opts)
    except (RuntimeError, ValueError) as exc:
        if lsf_options is not None or not fit_lsf:
            raise
        logger.warning(f"Full LSF model failed ({exc}); using pipeline default")
        apstar = rv.visitcomb(starvisits[good], starver, load=load, apred=load.apred,
                              telescope=telescope, logger=logger, fit_lsf=fit_lsf,
                              lsf_options={})
    return apstar.filename, starvisits


def main(argv=None):
    import argparse
    import traceback
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sample", help="FITS table with apogee_id, telescope, field")
    p.add_argument("--dr17-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--clobber", action="store_true")
    a = p.parse_args(argv)
    t = Table.read(a.sample)
    for r in t:
        obj, tel, fld = (str(r[c]).strip() for c in ("apogee_id", "telescope", "field"))
        try:
            path, _ = rerun_star(obj, tel, fld, a.dr17_root, a.out_root, clobber=a.clobber)
            print(obj, "OK", path, flush=True)
        except Exception as exc:
            print(obj, "FAILED", type(exc).__name__, exc, flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
