"""
Tests for the SDSS-5 / SDSS-6 database layouts in apogee_drp.database.catalogdb.

The SDSS-5 (sdss5db) and SDSS-6 (sdss6db) targetdb/catalogdb layouts differ:
SDSS-6's targetdb.target has no pk (carton_to_target carries the catalogid),
and SDSS-6 has no catalogdb.sdss_id_stacked.  These tests replace the database
session with a fake that records each query and answers the layout lookup,
and check that each function builds the right SQL for each layout.

Steps covered
-------------
1. dblayout() reads the layout once per database and caches it.
2. target_join() gives each layout's target/carton_to_target join.
3. getsdssid(), gettargeting(), getdesign() and coords2catid() use the
   SDSS-5 SQL on an SDSS-5 database and the SDSS-6 SQL on an SDSS-6 one.
4. gettargeting() leaves the (SDSS-5) semaphore targeting flags empty for SDSS-6.
"""
import sys
import types

import numpy as np
import pytest
from astropy.table import Table

# sdss_semaphore is a pipeline dependency but may be missing where the tests
# run; only its TargetingFlags class is imported by catalogdb
if "sdss_semaphore" not in sys.modules:
    try:
        import sdss_semaphore.targeting  # noqa: F401
    except ImportError:
        semaphore = types.ModuleType("sdss_semaphore")
        targeting = types.ModuleType("sdss_semaphore.targeting")

        class TargetingFlags:                       # minimal stand-in
            mapping = {}
        targeting.TargetingFlags = TargetingFlags
        semaphore.targeting = targeting
        sys.modules["sdss_semaphore"] = semaphore
        sys.modules["sdss_semaphore.targeting"] = targeting

import apogee_drp
from apogee_drp.database import catalogdb

LAYOUTS = {"sdss5db": (True, True), "sdss6db": (False, False)}


class FakeSession:
    """A stand-in for apogeedb.DBSession that records queries.

    Parameters
    ----------
    database : str
        'sdss5db' or 'sdss6db': which layout the layout lookup reports.
    log : list
        Every SQL string queried is appended here.
    rows : Table, optional
        Returned (as fmt='table') for every other query.
    """

    def __init__(self, database, log, rows=None):
        self.database, self.log, self.rows = database, log, rows

    def query(self, sql=None, fmt="numpy", **kwargs):
        self.log.append(sql)
        if "information_schema" in sql:
            # the dblayout() lookup: column names first, then the row
            return [("target_pk", "sdss_id_stacked"), LAYOUTS[self.database]]
        return self.rows if self.rows is not None else Table()

    def close(self):
        pass


@pytest.fixture
def fakedb(monkeypatch):
    """Point catalogdb at a fake database; returns a function to pick it.

    Calling ``use(database, rows=None)`` makes every new DBSession a
    FakeSession for that database and returns the list of queries run.
    """
    monkeypatch.setattr(catalogdb, "_LAYOUTS", {})

    def use(database, rows=None):
        log = []
        monkeypatch.setattr(apogee_drp, "database_name", lambda: database)
        monkeypatch.setattr(catalogdb.apogeedb, "DBSession",
                            lambda *a, **k: FakeSession(database, log, rows))
        return log
    return use


# 1. dblayout ------------------------------------------------------------------
def test_dblayout_reads_each_database_once(fakedb):
    log = fakedb("sdss6db")
    assert catalogdb.dblayout() == {"target_pk": False, "sdss_id_stacked": False}
    catalogdb.dblayout()
    assert sum("information_schema" in q for q in log) == 1     # cached

    fakedb("sdss5db")                                           # another database
    assert catalogdb.dblayout() == {"target_pk": True, "sdss_id_stacked": True}


# 2. target_join ---------------------------------------------------------------
@pytest.mark.parametrize("database, expected", [
    ("sdss5db", "t.pk = ct.target_pk"),
    ("sdss6db", "t.catalogid = ct.catalogid"),
])
def test_target_join(fakedb, database, expected):
    fakedb(database)
    assert catalogdb.target_join("t", "ct") == expected


# 3. the queries -------------------------------------------------------------
def _last_query(log):
    """The last query that is not the layout lookup."""
    return [q for q in log if "information_schema" not in q][-1]


@pytest.mark.parametrize("database", ["sdss5db", "sdss6db"])
def test_getsdssid(fakedb, database):
    rows = Table({"sdss_id": [11, 12], "ra_sdss_id": [1.0, 2.0], "dec_sdss_id": [3.0, 4.0],
                  "catalogid": [101, 102], "version_id": [31, 31]})
    log = fakedb(database, rows)
    out = catalogdb.getsdssid([102, 101])
    sql = _last_query(log)
    assert ("sdss_id_stacked" in sql) == (database == "sdss5db")
    assert "in (102,101)" in sql
    assert list(out["sdss_id"]) == [12, 11]                     # in the input order


@pytest.mark.parametrize("database", ["sdss5db", "sdss6db"])
def test_gettargeting(fakedb, database):
    rows = Table({"sdss_id": [11], "sdss5_target_pks": ["5"], "sdss5_target_carton_pks": ["7"],
                  "sdss5_target_cartons": ["c"], "sdss5_target_catalogids": ["101"]})
    log = fakedb(database, rows)
    out = catalogdb.gettargeting([11])
    sql = _last_query(log)
    if database == "sdss5db":
        assert "t.pk = ct.target_pk" in sql and "STRING_AGG(DISTINCT t.pk::text" in sql
    else:
        assert "t.catalogid = ct.catalogid" in sql
        # SDSS-6 targets have no pk: carton_to_target's pk is used instead
        assert "STRING_AGG(DISTINCT ct.pk::text" in sql and "t.pk = " not in sql
        # 4. SDSS-5 semaphore bits are not applied to SDSS-6 cartons
        assert out["sdss5_target_flagshex"][0] == ""
    assert out["sdss_id"][0] == 11


@pytest.mark.parametrize("database", ["sdss5db", "sdss6db"])
def test_getdesign(fakedb, database):
    log = fakedb(database, Table({"catalogid": [101]}))
    catalogdb.getdesign(847334)
    sql = _last_query(log)
    join = "t.pk = ct.target_pk" if database == "sdss5db" else "t.catalogid = ct.catalogid"
    assert "join targetdb.target as t on " + join in sql
    # every table is schema-qualified (no reliance on the search_path)
    for table in ("magnitude", "carton", "target"):
        assert "join targetdb." + table in sql


@pytest.mark.parametrize("database", ["sdss5db", "sdss6db"])
def test_coords2catid(fakedb, database):
    log = fakedb(database, Table({"sdss_id": [11]}))
    catalogdb.coords2catid([10.0, 20.0], [-5.0, 5.0], dcr=2.0)
    sql = _last_query(log)
    assert "(VALUES (10.0,-5.0),(20.0,5.0) )" in sql
    if database == "sdss5db":
        assert "catalogdb.sdss_id_stacked" in sql
        assert "q3c_join(v.column1,v.column2,s.ra_sdss_id,s.dec_sdss_id," in sql
    else:
        assert "sdss_id_stacked" not in sql
        assert "q3c_join(v.column1,v.column2,c.ra,c.dec," in sql
        assert "distinct on (f.sdss_id)" in sql and "as materialized" in sql
