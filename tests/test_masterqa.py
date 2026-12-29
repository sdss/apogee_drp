"""QA check of the master calibration rows (plan/masterqa.py, M5b)."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from apogee_drp.plan import masterqa


class Load:
    telescope = "apo25m"
    apred = "daily"

    def __init__(self, root):
        self.root = Path(root)

    def filename(self, kind, num, chip):
        return str(self.root / f"ap2D-{chip}-{int(num):08d}.fits")


class Node:
    def __init__(self, caltype, name):
        self.caltype, self.name = caltype, name


class Graph:
    def __init__(self, required):
        self.required = required

    def required_by_type(self, missing_only=True):
        return self.required


def _table(rows, dtype):
    return np.array(rows, dtype=dtype)


def _ap2d(load, num, qamask=None):
    head = fits.Header()
    if qamask is not None:
        head["QAMASK"] = qamask
        head["QAFLUX"] = 10.0
    fits.PrimaryHDU(header=head).writeto(load.filename("2D", num, "b"))


def test_row_exposures():
    sparse = _table([("1", "10-12", "20,21")],
                    [("name", "U10"), ("frames", "U20"), ("darkframes", "U20")])[0]
    assert masterqa.row_exposures("sparse", sparse) == [10, 11, 12, 20, 21]
    fiber = _table([("53920003",)], [("name", "U10")])[0]
    assert masterqa.row_exposures("fiber", fiber) == [53920003]
    persist = {"name": "13400061", "darkid": 13400061, "flatid": 13400060}
    assert masterqa.row_exposures("persist", persist) == [13400060, 13400061]
    bpm = {"name": "1", "darkid": 5, "flatid": 6}
    assert masterqa.row_exposures("bpm", bpm) == []


def test_check_master_rows_reports_failed_and_unknown(tmp_path):
    load = Load(tmp_path)
    _ap2d(load, 10, 0)
    _ap2d(load, 11, 16)       # flux out of range
    _ap2d(load, 12)           # an ap2D without QA cards
    cal = {"flat": _table([("10", "10-13")], [("name", "U10"), ("frames", "U20")]),
           "bpm": _table([("10", 1, 2)], [("name", "U10"), ("darkid", int), ("flatid", int)])}
    graph = Graph({"flat": ["10"], "bpm": ["10"], "modelpsf": ["x"]})
    out = masterqa.check_master_rows(load, graph, cal)
    assert out == [{"caltype": "flat", "name": "10", "failed": [(11, 16)],
                    "unknown": [12, 13]}]


def test_database_qa_wins(tmp_path, monkeypatch):
    load = Load(tmp_path)
    _ap2d(load, 10, 16)

    class DB:
        def query(self, sql=None, **kw):
            assert "proctype='AP3D'" in sql and "num in (10,11)" in sql
            return np.array([(10, 0)], dtype=[("num", int), ("qa_mask", int)])
    monkeypatch.setattr(masterqa, "_columns", lambda db: ["num", "qa_mask"])
    assert masterqa.exposure_qa(load, [11, 10], db=DB()) == {10: 0, 11: None}


def test_database_without_qa_columns_uses_headers(tmp_path, monkeypatch):
    load = Load(tmp_path)
    _ap2d(load, 10, 4)
    monkeypatch.setattr(masterqa, "_columns", lambda db: ["num"])
    assert masterqa.exposure_qa(load, [10], db=object()) == {10: 4}


def test_stored_check_reads_headers_and_checks_only_the_unknown(tmp_path, monkeypatch):
    """Stored QA is used as it is; check.check runs only for exposures
    without a stored result (M9: no recomputed QA)."""
    load = Load(tmp_path)
    _ap2d(load, 101, qamask=0)
    _ap2d(load, 102, qamask=8)
    _ap2d(load, 103)                      # older ap2D: no QA cards
    called = []

    def fake_check(nums, apred, telescope, verbose=False, logger=None):
        called.append(list(nums))
        out = np.zeros(len(nums), dtype=[("num", int), ("exptype", "U50"), ("mask", int), ("okay", bool)])
        out["num"], out["exptype"], out["mask"] = nums, "DOMEFLAT", 0
        out["okay"] = True
        return out
    monkeypatch.setattr(masterqa.check, "check", fake_check)
    out = masterqa.stored_check(load, [103, 101, 102], exptypes=["DOMEFLAT", "OBJECT", "ARCLAMP"])
    assert called == [[103]]
    assert list(out["num"]) == [103, 101, 102]
    assert list(out["mask"]) == [0, 0, 8] and list(out["okay"]) == [True, True, False]
    assert list(out["exptype"]) == ["DOMEFLAT", "OBJECT", "ARCLAMP"]
    # Everything stored: no check at all
    called.clear()
    masterqa.stored_check(load, [101, 102])
    assert called == []
