"""Visit-level summary products: apVisitSum, apTellstar and the database.

After the apVisit files are written, ap1dvisit collects one row per star
(the IDL ``visitstr``) into the apVisitSum file, copies each row into HDU 11
of the star's apVisit file, and loads the rows into the ``apogee_drp.visit``
database table.  The telluric-star fits of all exposures go to the apTellstar
file.

==============================  ===============================================
Function                        Does
==============================  ===============================================
:func:`select_visit_objects`    Fibers that get a visit-summary row
:func:`build_visit_rows`        The visitstr rows (80 columns, IDL types)
:func:`write_visit_summary`     apVisitSum file + HDU 11 of each apVisit
:func:`ingest_visits`           Load the rows into the database
:func:`write_tellstar_summary`  apTellstar file
==============================  ===============================================
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from .io import idl_table
from .visit import Visit

# ap1dvisit.pro visitstr (column order and IDL types)
VISITSTR_FIELDS = [
    ("apogee_id", ""), ("target_id", ""), ("file", ""), ("uri", ""),
    ("apred_vers", ""), ("fiberid", np.int16(0)), ("plate", "0"),
    ("exptime", np.float32(0)), ("nframes", np.int32(0)), ("mjd", np.int32(0)),
    ("telescope", ""), ("survey", ""), ("field", ""), ("design", ""),
    ("programname", ""), ("objtype", ""), ("assigned", np.int16(0)),
    ("on_target", np.int16(0)), ("valid", np.int16(0)), ("too", "F"),
    ("delta_ra", np.float64(0)), ("delta_dec", np.float64(0)),
    ("ra", np.float64(0)), ("dec", np.float64(0)), ("glon", np.float64(0)),
    ("glat", np.float64(0)), ("healpix", np.int32(0)),
    ("relflux", np.float32(0)), ("mtpflux", np.float32(0)),
    ("jmag", np.float32(0)), ("jerr", np.float32(0)), ("hmag", np.float32(0)),
    ("herr", np.float32(0)), ("kmag", np.float32(0)), ("kerr", np.float32(0)),
    ("src_h", ""), ("pmra", np.float32(0)), ("pmdec", np.float32(0)), ("pm_src", ""),
    ("apogee_target1", np.int32(0)), ("apogee_target2", np.int32(0)),
    ("apogee_target3", np.int32(0)), ("apogee_target4", np.int32(0)),
    ("sdss5_target_pks", ""), ("sdss5_target_catalogids", ""),
    ("sdss5_target_carton_pks", ""), ("sdss5_target_cartons", ""),
    ("sdss5_target_flagshex", ""), ("brightneicount", np.int16(0)),
    ("brightneiflag", np.int16(0)), ("brightneifluxfrac", np.float32(0)),
    ("catalogid", np.int64(0)), ("sdss_id", np.int64(0)),
    ("ra_sdss_id", np.float64(0)), ("dec_sdss_id", np.float64(0)),
    ("gaia_release", ""), ("gaia_sourceid", np.int64(0)),
    ("gaia_plx", np.float32(0)), ("gaia_plx_error", np.float32(0)),
    ("gaia_pmra", np.float32(0)), ("gaia_pmra_error", np.float32(0)),
    ("gaia_pmdec", np.float32(0)), ("gaia_pmdec_error", np.float32(0)),
    ("gaia_gmag", np.float32(0)), ("gaia_gerr", np.float32(0)),
    ("gaia_bpmag", np.float32(0)), ("gaia_bperr", np.float32(0)),
    ("gaia_rpmag", np.float32(0)), ("gaia_rperr", np.float32(0)),
    ("sdssv_apogee_target0", np.int64(0)), ("firstcarton", ""), ("cadence", ""),
    ("program", ""), ("category", ""), ("targflags", ""), ("snr", np.float32(0)),
    ("visitflag", np.int32(0)), ("visitflags", ""), ("dateobs", ""),
    ("jd", np.float64(0)),
]


def _strings(fiberdata: Any, name: str) -> np.ndarray:
    """Column ``name`` of the fiber table as stripped strings."""
    return np.char.strip(np.asarray(fiberdata[name]).astype(str))


def select_visit_objects(fiberdata: Any, *, fps: bool) -> np.ndarray:
    """Indices of the fibers that get an apVisitSum row.

    Science fibers (spectrograph 2, hole type OBJECT, object type STAR or
    HOT_STD) with a real 2MASS-style ID.  In the FPS era the fiber must also
    be assigned, on target and valid.

    Parameters
    ----------
    fiberdata : structured array or Table
        The plugmap fiber table.
    fps : bool
        Apply the FPS assigned/on_target/valid cuts.

    Returns
    -------
    indices : ndarray of int
        Row indices into ``fiberdata``.
    """
    spectrograph = np.asarray(fiberdata["spectrographid"]).astype(int)
    holetype = _strings(fiberdata, "holetype")
    objtype = _strings(fiberdata, "objtype")
    apogee_id = _strings(fiberdata, "tmass_style")
    keep = ((spectrograph == 2) & (holetype == "OBJECT")
            & np.isin(objtype, ("STAR", "HOT_STD"))
            & (objtype != "SKY") & (objtype != "none") & (apogee_id != "2MNone"))
    if fps:
        keep &= ((np.asarray(fiberdata["assigned"]).astype(int) == 1)
                 & (np.asarray(fiberdata["on_target"]).astype(int) == 1)
                 & (np.asarray(fiberdata["valid"]).astype(int) == 1))
    return np.flatnonzero(keep)


def _row_value(row: Any, name: str, default: Any = None) -> Any:
    """Field ``name`` of a fiber-table row, or ``default``."""
    names = getattr(row, "colnames", None) or getattr(getattr(row, "dtype", None), "names", None) or ()
    return row[name] if name in names else default


def build_visit_rows(
    visit: Visit,
    plugmap: Any,
    object_indices: np.ndarray,
    *,
    nframes: int,
    visit_files: Sequence[str] = (),
) -> Table:
    """Build the apVisitSum rows (the IDL ``visitstr``) of the visit.

    Each row starts with the matching plugmap columns and adds the visit
    information: the apVisit file name and URI, plate, field, design, MJD,
    telescope, survey, Galactic coordinates, targeting flags, and the
    exposure time, JD, S/N, relative flux and visit flags read from the
    apVisit header.

    Parameters
    ----------
    visit : Visit
    plugmap : dict
        Plate data; ``plugmap["fiberdata"]`` is the fiber table.
    object_indices : ndarray of int
        Rows of the fiber table to include (see :func:`select_visit_objects`).
    nframes : int
        Number of exposures in the visit.
    visit_files : sequence of str, optional
        apVisit files just written.  The file of a fiber is taken from here
        when present, else from :meth:`Visit.visit_file`.

    Returns
    -------
    rows : astropy.table.Table
        One row per object, with the 80 columns of :data:`VISITSTR_FIELDS`
        (upper-case names, IDL types).
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from ...utils import bitmask

    fiberdata = plugmap["fiberdata"]
    names = [name for name, _ in VISITSTR_FIELDS]
    lookup = {str(n).lower(): n for n in (getattr(fiberdata, "colnames", None)
                                           or fiberdata.dtype.names)}
    programname = ""
    for key in ("programname", "PROGRAMNAME"):
        value = plugmap.get(key)
        if value is not None:
            programname = str(np.atleast_1d(value)[0]).strip()
            break
    files_by_fiber: dict[int, str] = {}
    for filename in visit_files:
        try:
            files_by_fiber[int(Path(filename).stem.rsplit("-", 1)[-1])] = filename
        except ValueError:
            pass
    starmask = bitmask.StarBitMask()
    rows = []
    for index in np.asarray(object_indices, dtype=int):
        row = fiberdata[index]
        values = {name: default for name, default in VISITSTR_FIELDS}
        # STRUCT_ASSIGN,objdata[istar],visitstr,/nozero
        for name in names:
            if name in lookup:
                item = row[lookup[name]]
                if isinstance(item, (bool, np.bool_)):
                    item = "T" if item else "F"
                values[name] = item
        fiber = int(_row_value(row, "fiberid"))
        obj = str(_row_value(row, "tmass_style", "")).strip()
        filename = files_by_fiber.get(fiber)
        if filename is None:
            filename = visit.visit_file(fiber, obj)
        header = fits.getheader(filename, 0)
        if "gaia_sourceid" in lookup and str(values["gaia_sourceid"]).strip() == "":
            values["gaia_sourceid"] = -1
        coord = SkyCoord(float(values["ra"]) * u.deg, float(values["dec"]) * u.deg,
                         frame="fk5", equinox="J2000")
        # aploadvisit.pro: str.visitflag = sxpar(head,'VISITFLG')
        visitflag = int(header.get("VISITFLG", header.get("STARFLAG", 0)))
        values.update(
            apogee_id=obj,
            target_id=str(_row_value(row, "object", "")).strip(),
            file=Path(filename).name,
            uri=os.path.relpath(filename, os.environ.get("MWM_ROOT", "/")),
            apred_vers=visit.apred,
            fiberid=fiber,
            plate=str(visit.plateid).strip(),
            field=str(visit.field).strip(),
            design=visit.designid,
            exptime=float(header.get("EXPTIME", 0.0)),
            nframes=int(nframes),
            mjd=int(visit.mjd),
            telescope=visit.telescope,
            glon=float(coord.galactic.l.deg),
            glat=float(coord.galactic.b.deg),
            apogee_target1=_row_value(row, "target1", 0),
            apogee_target2=_row_value(row, "target2", 0),
            apogee_target3=_row_value(row, "target3", 0),
            apogee_target4=_row_value(row, "target4", 0),
            survey=visit.survey,
            programname=programname,
            dateobs=str(header.get("DATE-OBS", "")),
            jd=float(header.get("JD-MID", header.get("JD", 0.0))),
            snr=float(header.get("SNR", 0.0)),
            relflux=float(header.get("RELFLUX", 1.0)),
            mtpflux=float(header.get("MTPFLUX", 1.0)),
            visitflag=visitflag,
            visitflags=starmask.getname(visitflag),
        )
        if visit.plateid >= 15000:
            values["targflags"] = bitmask.targflags(
                int(values["sdssv_apogee_target0"]), 0, 0, 0, survey="sdss5")
        else:
            values["targflags"] = bitmask.targflags(
                int(values["apogee_target1"]), int(values["apogee_target2"]),
                int(values["apogee_target3"]), int(values["apogee_target4"]),
                survey=visit.survey.lower())
        rows.append(values)
    table = Table()
    for name, default in VISITSTR_FIELDS:
        column = [r[name] for r in rows]
        if isinstance(default, str):
            table[name.upper()] = np.asarray([str(v).strip() for v in column] or [""])[:len(rows)]
        else:
            table[name.upper()] = np.asarray(column, dtype=np.asarray(default).dtype) \
                if rows else np.zeros(0, dtype=np.asarray(default).dtype)
    return table


def write_visit_summary(visit: Visit, rows: Table, source_frame: Any) -> str:
    """Write the apVisitSum file and copy each row into its apVisit file.

    Parameters
    ----------
    visit : Visit
    rows : astropy.table.Table
        From :func:`build_visit_rows`.
    source_frame : VisitFrame
        The combined visit; its chip-a header supplies EXPTIME, JD-MID,
        UT-MID, NCOMBINE and NPAIRS.

    Returns
    -------
    filename : str
        The apVisitSum file written.

    Notes
    -----
    Each row is written as HDU 11 of the apVisit file named in its FILE
    column (replacing an existing HDU 11), as IDL ``MWRFITS,visitstr``.
    """
    import getpass
    import platform
    import time as _time

    filename = visit.visitsum_file
    source = getattr(getattr(source_frame, "chipa", None), "header", None) or fits.Header()
    header = fits.Header()
    header["PLATEID"] = int(visit.plateid)
    header["MJD"] = int(visit.mjd)
    header["EXPTIME"] = (source.get("EXPTIME", 0.0), "Total visit exptime per dither pos")
    for key, comment in (("JD-MID", " JD at midpoint of visit"),
                         ("UT-MID", " Date at midpoint of visit")):
        if key in source:
            header[key] = (source[key], comment)
    header["NCOMBINE"] = int(source.get("NCOMBINE", 1))
    if "NPAIRS" in source:
        header["NPAIRS"] = (source["NPAIRS"], " Number of dither pairs combined")
    header["V_APRED"] = (visit.software_version, "apogee software version")
    header["APRED"] = (visit.apred, "apogee reduction version")
    lead = "AP1DVISIT: "
    header.add_history(lead + _time.ctime())
    header.add_history(lead + f"{getpass.getuser()} on {platform.node()}")
    header.add_history(lead + f"Python {platform.python_version()}")
    nrows = 0 if rows is None else len(rows)
    header.add_history(lead + f"apVisit information for {nrows} Spectra")
    table = Table(rows)
    hdul = fits.HDUList([fits.PrimaryHDU(header=header), fits.table_to_hdu(table)])
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    hdul.writeto(filename, overwrite=True)
    # MWRFITS,visitstr,visitfile: append each row to its apVisit file
    directory = Path(visit.plate_dir)
    for irow in range(nrows):
        visitfile = directory / str(table["FILE"][irow])
        if not visitfile.exists():
            continue
        with fits.open(visitfile, mode="update") as hdul_visit:
            hdu = fits.BinTableHDU(table[irow:irow + 1])
            if len(hdul_visit) > 11:
                hdul_visit[11] = hdu
            else:
                hdul_visit.append(hdu)
    return filename


def ingest_visits(rows: Table) -> None:
    """Load apVisitSum rows into the ``apogee_drp.visit`` database table.

    Same as IDL ``DBINGEST_VISIT``.

    Parameters
    ----------
    rows : astropy.table.Table
        From :func:`build_visit_rows`.
    """
    from ...database import apogeedb

    db = apogeedb.DBSession()
    try:
        db.ingest("visit", rows)
    finally:
        db.close()


def write_tellstar_summary(visit: Visit, tellstars: Sequence[Any]) -> str | None:
    """Write the apTellstar file: the telluric-star fits of all exposures.

    Parameters
    ----------
    visit : Visit
    tellstars : sequence of dict
        One entry per exposure, from the telluric correction (each with an
        ``im`` frame number).

    Returns
    -------
    filename : str or None
        The file written, or None if there were no telluric stars.
    """
    if not tellstars:
        return None
    filename = visit.tellstar_file
    tables = [Table({str(key): np.asarray(value).reshape((1,) + np.asarray(value).shape)
                     for key, value in item.items()})
              for item in tellstars]
    combined = tables[0] if len(tables) == 1 else vstack(tables)
    combined = idl_table(combined)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    combined.write(filename, overwrite=True)
    return filename
