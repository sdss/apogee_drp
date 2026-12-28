"""QA check of the master calibration rows, before ``mkmastercals`` builds.

Master calibrations are chosen once per era by a person, in the master
calibration file (``data/cal/apogee-n.par``, ``apogee-s.par``): each row
names the exposures it is built from.  The exposure QA check (``3d`` step,
``plan/check.py``) is stored with each exposure: in the ap2D chip-b header
(QAMASK) and in ``apogee_drp.exposure_status`` (QA_MASK, AP3D rows).  This
module looks up the QA of every exposure named by the rows ``mkmastercals``
is about to build and reports the rows that name an exposure that failed.

It reports and does not stop the build: the rows are reviewed choices, and
an exposure may fail a nightly rule on purpose (e.g. a dark with lamps
off).  The person decides.

1. ``row_exposures``: the exposures a row names (``frames``, sparse
   ``darkframes``, fiber and Littrow ``name``, persistence ``darkid`` and
   ``flatid``).
2. ``exposure_qa``: their QA masks, from the database (latest AP3D row of
   each exposure with a QA_MASK), else from the chip-b ap2D header in the
   exposures directory, else unknown (None).
3. ``check_master_rows``: for every row of the graph still to build,
   the exposures that failed (mask != 0) and the ones without QA.

Example
-------
>>> from apogee_drp.plan import masterqa
>>> problems = masterqa.check_master_rows(load, graph, allcaldict, logger=logger)  # doctest: +SKIP
"""

import os

import numpy as np
from astropy.io import fits

from ..apred.cal.index import getnums
from . import check

# Columns of the master calibration file that hold exposure numbers
ROW_EXPOSURE_FIELDS = {
    "dark": ("frames",),
    "flat": ("frames",),
    "sparse": ("frames", "darkframes"),
    "fiber": ("name",),
    "wave": ("frames",),
    "multiwave": ("frames",),
    "lsf": ("frames",),
    "littrow": ("name",),
    "persist": ("darkid", "flatid"),
}


def row_exposures(caltype, row):
    """Exposure numbers named by one master calibration row.

    Parameters
    ----------
    caltype : str
        Calibration type (``dark``, ``flat``, ``sparse``, ...).
    row : numpy record or dict
        The row of the master calibration file.

    Returns
    -------
    list of int
        Sorted, unique; empty for a type without exposures (``bpm``,
        ``modelpsf``, ...).
    """
    names = row.dtype.names if hasattr(row, "dtype") else tuple(row.keys())
    nums = []
    for field in ROW_EXPOSURE_FIELDS.get(caltype, ()):
        if field not in names:
            continue
        value = str(row[field]).strip()
        if value in ("", "0", "None"):
            continue
        nums += [int(n) for n in getnums(value) if int(n) > 0]
    return sorted(set(nums))


def _columns(db, table="exposure_status"):
    """Column names of an apogee_drp table (lower case), as
    ``apogeedrp.exposure_status_columns`` (not imported: it pulls in the
    plotting modules)."""
    cur = db.connection.cursor()
    cur.execute("select column_name from information_schema.columns where "
                "table_schema='apogee_drp' and table_name='" + table + "'")
    cols = [c[0].lower() for c in cur.fetchall()]
    cur.close()
    return cols


def _qa_from_db(db, load, nums):
    """Latest AP3D QA_MASK of each exposure in exposure_status, if the table
    has the QA columns (docs/design/sql/alter_exposure_status_qa.sql)."""
    if "qa_mask" not in _columns(db):
        return {}
    sql = ("select distinct on (num) num, qa_mask from apogee_drp.exposure_status"
           " where proctype='AP3D' and qa_mask is not null"
           " and telescope='" + load.telescope + "' and apred_vers='" + load.apred + "'"
           " and num in (" + ",".join(str(int(n)) for n in nums) + ")"
           " order by num, checktime desc")
    rows = db.query(sql=sql)
    if rows is None or len(rows) == 0:
        return {}
    return {int(r["num"]): int(r["qa_mask"]) for r in rows}


def _qa_from_header(load, num):
    """QAMASK of the exposure's chip-b ap2D in the exposures directory."""
    filename = load.filename("2D", num=int(num), chip="b")
    if not os.path.exists(filename):
        return None
    try:
        mask, _ = check.qa_from_header(fits.getheader(filename))
    except Exception:
        return None
    return mask


def exposure_qa(load, nums, db=None):
    """QA mask of each exposure: database, else ap2D header, else None.

    Parameters
    ----------
    load : ApLoad
    nums : sequence of int
    db : DBSession, optional
        Default: no database lookup.

    Returns
    -------
    dict
        Exposure number -> QA mask (0 passed) or None (unknown).
    """
    nums = sorted(set(int(n) for n in nums))
    qa = {}
    if db is not None and nums:
        qa.update(_qa_from_db(db, load, nums))
    for num in nums:
        if num not in qa:
            qa[num] = _qa_from_header(load, num)
    return qa


def stored_check(load, nums, exptypes=None, db=None, verbose=False, logger=None):
    """The exposure QA in check.check's format, from the stored results.

    1. The stored QA mask of each exposure (exposure_qa: the database if
       db is given, else the chip-b ap2D header QAMASK written by ap3d).
    2. check.check, which reads the ap2D, only for the exposures with no
       stored result (ap2Ds made before ap3d stored its QA).

    Parameters
    ----------
    load : ApLoad
    nums : sequence of int
    exptypes : sequence of str, optional
        The exposure types (for the output and the log), in nums' order.
    db : DBSession, optional
    verbose : bool, optional
        Log one line per exposure, as check.check does.
    logger : logger, optional

    Returns
    -------
    numpy structured array
        num, exptype, mask, okay; in nums' order.
    """
    from dlnpyutils import utils as dln
    if logger is None:
        logger = dln.basiclogger()
    nums = [int(n) for n in nums]
    dt = np.dtype([("num", int), ("exptype", (str, 50)), ("mask", int), ("okay", bool)])
    out = np.zeros(len(nums), dtype=dt)
    out["num"] = nums
    if exptypes is not None:
        out["exptype"] = [str(e) for e in exptypes]
    qa = exposure_qa(load, nums, db=db)
    unknown = [n for n in nums if qa.get(n) is None]
    if unknown:
        logger.info("%d of %d exposures without a stored QA result: running check.check"
                    % (len(unknown), len(nums)))
        chk = check.check(unknown, load.apred, load.telescope, verbose=False, logger=logger)
        for c in chk:
            qa[int(c["num"])] = int(c["mask"])
            if exptypes is None:
                out["exptype"][nums.index(int(c["num"]))] = c["exptype"]
    out["mask"] = [qa[n] for n in nums]
    out["okay"] = out["mask"] == 0
    if verbose:
        logger.info("NUM           EXPTYPE      MASK   OKAY")
        for r in out:
            logger.info("%8d  %13s  %5d  %6s  %s" % (r["num"], r["exptype"], r["mask"], r["okay"],
                                                    ", ".join(check.bitmask(int(r["mask"]))[1])))
    return out


def check_master_rows(load, graph, allcaldict, *, db=None, logger=None):
    """Report the master rows to be built that name an exposure that failed QA.

    Parameters
    ----------
    load : ApLoad
    graph : CalibrationGraph
        From ``calibration_dependency_tree``; its missing nodes are checked.
    allcaldict : dict
        ``cal.index.readcal`` of the master calibration file.
    db : DBSession, optional
    logger : logger, optional

    Returns
    -------
    list of dict
        One per checked row with exposures: ``caltype``, ``name``,
        ``failed`` (list of (num, mask)), ``unknown`` (list of num).
    """
    out = []
    required = graph.required_by_type(missing_only=True)
    rows = []
    for caltype, names in sorted(required.items()):
        table = allcaldict.get(caltype)
        if caltype not in ROW_EXPOSURE_FIELDS or table is None or len(table) == 0:
            continue
        for name in sorted(names, key=str):
            match = [r for r in table if str(r["name"]).strip() == str(name).strip()]
            if match:
                rows.append((caltype, str(name), row_exposures(caltype, match[0])))
    qa = exposure_qa(load, [n for _, _, nums in rows for n in nums], db=db)
    for caltype, name, nums in rows:
        if not nums:
            continue
        failed = [(n, qa[n]) for n in nums if qa.get(n) not in (None, 0)]
        unknown = [n for n in nums if qa.get(n) is None]
        out.append({"caltype": caltype, "name": name, "failed": failed, "unknown": unknown})
        if logger is not None:
            if failed:
                logger.warning(f"{caltype} {name}: {len(failed)} of {len(nums)} exposures failed QA: "
                               + ", ".join(f"{n} (QAMASK={m})" for n, m in failed))
            if unknown:
                logger.info(f"{caltype} {name}: no QA for {len(unknown)} of {len(nums)} exposures")
    if logger is not None:
        nbad = sum(1 for r in out if r["failed"])
        logger.info(f"Master rows QA: {len(out)} rows checked, {nbad} name an exposure that failed")
    return out
