"""Exposure QA in the ap3d headers and the streaming gather (M0b).

See docs/design/ap2d-stage.md, section 4.12 (design branch
claude/ap2d-stage-design-375673).
"""

import importlib
import sys
import types

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import ap3d
from apogee_drp.plan import check
from apogee_drp.utils import slurm


def _expinfo(**kw):
    info = {"exists3d": True, "nread": 10, "gangstate": "", "shutter": "",
            "calshutter": "", "exists2d": True, "filename2d": "x", "exptype": "OBJECT"}
    info.update(kw)
    return info


def _image(value):
    return np.full((2048, 2048), value, dtype=np.float32)


# --------------------------------------------------------------------------
# check.py: measurement and rules
# --------------------------------------------------------------------------

class TestFluxMetric:
    # A constant image v gives v for the medians, and 8v for the metrics
    # that sum 8 rows when rebinning in the spatial axis.
    @pytest.mark.parametrize("exptype,factor,thresh,toohigh", [
        ("dark", 1, 100, True),
        ("object", 8, 100, False),
        ("skyflat", 8, 200, False),
        ("domeflat", 8, 500, False),
        ("quartzflat", 8, 500, False),
        ("fpi", 8, 70, False),
        ("internalflat", 1, 300, False),
    ])
    def test_constant_image(self, exptype, factor, thresh, toohigh):
        flux, t, high = check.flux_metric(exptype, _image(5.0))
        assert flux == pytest.approx(5.0 * factor)
        assert (t, high) == (thresh, toohigh)

    @pytest.mark.parametrize("head,thresh", [
        ({"LAMPUNE": True}, 40), ({"LAMPTHAR": True}, 1000), ({}, 10), (None, 10),
    ])
    def test_arclamp_threshold_from_lamp(self, head, thresh):
        assert check.flux_metric("arclamp", _image(1.0), head)[1] == thresh

    def test_unknown_type(self):
        with pytest.raises(ValueError):
            check.flux_metric("bias", _image(1.0))


class TestQACheck:
    def test_missing_3d_and_few_reads_return_early(self):
        assert check.qa_check("object", _expinfo(exists3d=False), "apo25m", im=_image(1e6)) == (1, None)
        assert check.qa_check("object", _expinfo(nread=2), "apo25m", im=_image(1e6)) == (2, None)
        assert check.qa_check("object", _expinfo(nread=None), "apo25m") == (2, None)

    @pytest.mark.parametrize("exptype,gang,bad", [
        ("object", "Podium", True), ("object", "FPS", False),
        ("skyflat", "Podium", True), ("domeflat", "Podium", True),
        ("quartzflat", "Podium", False), ("quartzflat", "FPS", True),
        ("arclamp", "FPS", True), ("fpi", "FPS", True), ("internalflat", "FPS", True),
        ("dark", "Podium", False), ("dark", "FPS", False),
    ])
    def test_gang_state(self, exptype, gang, bad):
        mask, _ = check.qa_check(exptype, _expinfo(gangstate=gang), "apo25m")
        assert bool(mask & 4) == bad
        # not checked at LCO
        mask, _ = check.qa_check(exptype, _expinfo(gangstate=gang), "lco25m")
        assert mask & 4 == 0

    @pytest.mark.parametrize("exptype,shutter,bad", [
        ("dark", "Open", True), ("dark", "Closed", False),
        ("object", "Closed", True), ("object", "Open", False),
        ("fpi", "Closed", True),
    ])
    def test_shutter(self, exptype, shutter, bad):
        mask, _ = check.qa_check(exptype, _expinfo(shutter=shutter), "apo25m")
        assert bool(mask & 8) == bad

    @pytest.mark.parametrize("exptype,checked", [
        ("quartzflat", True), ("arclamp", True), ("fpi", True), ("object", False), ("domeflat", False),
    ])
    def test_cal_shutter(self, exptype, checked):
        mask, _ = check.qa_check(exptype, _expinfo(calshutter=False), "apo25m")
        assert bool(mask & 8) == checked
        # a string value never matches False (as before)
        mask, _ = check.qa_check(exptype, _expinfo(calshutter="False"), "apo25m")
        assert mask & 8 == 0

    @pytest.mark.parametrize("value,bad", [(12.0, True), (13.0, False)])
    def test_object_flux(self, value, bad):
        # metric 8*(3*value) over 3 reads = 8*value, vs threshold 100
        mask, flux = check.qa_check("object", _expinfo(nread=3), "apo25m", im=_image(value * 3))
        assert flux == pytest.approx(8 * value)
        assert bool(mask & 16) == bad

    @pytest.mark.parametrize("value,bad", [(99.0, False), (101.0, True)])
    def test_dark_flux_too_high(self, value, bad):
        mask, flux = check.qa_check("dark", _expinfo(nread=4), "apo25m", im=_image(value * 4))
        assert flux == pytest.approx(value)
        assert bool(mask & 16) == bad

    def test_no_image_no_flux_check(self):
        assert check.qa_check("object", _expinfo(), "apo25m") == (0, None)


class TestCheckExposure:
    def test_reads_file_when_no_image(self, monkeypatch):
        monkeypatch.setattr(check.fits, "getdata", lambda f, ext: _image(0.0))
        out = check.check_exposure(1, "daily", "apo25m", expinfo=_expinfo())
        assert out["mask"] == 16 and out["okay"] is False and out["exptype"] == "OBJECT"

    def test_image_in_memory_is_used(self, monkeypatch):
        monkeypatch.setattr(check.fits, "getdata", lambda *a, **k: pytest.fail("file read"))
        # sky-line metric 8*200 over 10 reads = 160 >= 100
        out = check.check_exposure(1, "daily", "apo25m", im=_image(200.0), expinfo=_expinfo())
        assert out["mask"] == 0 and out["okay"] is True
        assert out["flux"] == pytest.approx(160.0)

    def test_unknown_type(self):
        out = check.check_exposure(1, "daily", "apo25m", expinfo=_expinfo(exptype="BIAS"))
        assert out["mask"] is None and out["okay"] is False

    def test_check_unknown_type_gives_mask_1(self, monkeypatch):
        monkeypatch.setattr(check, "getinfo", lambda *a: _expinfo(exptype="BIAS"))
        out = check.check([1], "daily", "apo25m", verbose=False)
        assert out["mask"][0] == 1 and not out["okay"][0]

    @pytest.mark.parametrize("name", ["dark", "object", "domeflat", "quartzflat", "arclamp",
                                      "fpi", "internalflat", "skyflat"])
    def test_type_functions_use_their_own_rules(self, monkeypatch, name):
        seen = {}

        def fake(num, apred, telescope, exptype=None, **kw):
            seen["exptype"] = exptype
            return {"mask": 7}

        monkeypatch.setattr(check, "check_exposure", fake)
        assert getattr(check, "check_" + name)(1, "daily", "apo25m") == 7
        assert seen["exptype"] == name


class TestHeaderCards:
    def test_round_trip(self):
        head = fits.Header()
        for k, v in check.qa_header_cards(16, 12.5).items():
            head[k] = v
        assert check.qa_from_header(head) == (16, 12.5)

    def test_unmeasured_flux_is_left_out(self):
        assert "QAFLUX" not in check.qa_header_cards(2, None)
        assert "QAFLUX" not in check.qa_header_cards(0, float("nan"))
        head = fits.Header()
        head["QAMASK"] = 2
        assert check.qa_from_header(head) == (2, None)

    def test_no_cards(self):
        assert check.qa_from_header(fits.Header()) == (None, None)
        assert check.qa_from_header(None) == (None, None)


# --------------------------------------------------------------------------
# ap3d: QA cards in the chip-b header
# --------------------------------------------------------------------------

class TestAP3DQAHook:
    def _result(self):
        flux = np.full((2048, 2048), np.nan, dtype=np.float64)
        return ap3d.ProcessResult(flux=flux, error=flux.copy(), mask=np.zeros((2048, 2048), int),
                                  header=fits.Header({"LAMPUNE": True}))

    def test_hook_runs_check_on_written_image(self, monkeypatch):
        seen = {}

        def fake(num, apred, telescope, im=None, head=None, **kw):
            seen.update(num=num, dtype=im.dtype, finite=bool(np.all(im == 0)), lamp=head["LAMPUNE"])
            return {"mask": 16, "flux": 3.5, "exptype": "ARCLAMP"}

        monkeypatch.setattr(check, "check_exposure", fake)
        cards = ap3d._qa_header_hook(58190020, "daily", "apo25m")(self._result())
        assert cards == check.qa_header_cards(16, 3.5)
        assert seen == {"num": 58190020, "dtype": np.float32, "finite": True, "lamp": True}

    def test_hook_failure_writes_no_cards(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("no raw header")

        monkeypatch.setattr(check, "check_exposure", boom)
        assert ap3d._qa_header_hook(1, "daily", "apo25m")(self._result()) == {}

    def test_unknown_type_writes_no_cards(self, monkeypatch):
        monkeypatch.setattr(check, "check_exposure",
                            lambda *a, **k: {"mask": None, "flux": None, "exptype": "BIAS"})
        assert ap3d._qa_header_hook(1, "daily", "apo25m")(self._result()) == {}

    def test_process_file_adds_cards_before_writing(self, monkeypatch, tmp_path):
        result = self._result()
        written = {}
        monkeypatch.setattr(ap3d, "read_calibrations", lambda **kw: {})
        monkeypatch.setattr(ap3d, "process_cube", lambda *a, **k: result)
        monkeypatch.setattr(ap3d, "_add_provenance_header", lambda *a, **k: None)
        monkeypatch.setattr(ap3d, "write_ap2d",
                            lambda output, res, overwrite=False: written.update(head=res.header.copy()))
        ap3d.process_file(tmp_path / "raw.fits", tmp_path / "out.fits",
                          header_cards=lambda res: {"QAMASK": (0, "test")})
        assert written["head"]["QAMASK"] == 0

    def test_nightly_ap3d_passes_hook_for_chip_b_only(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(ap3d, "process_file",
                            lambda raw, out, **kw: calls.append((out, kw.get("header_cards"))))

        class Load:
            def filename(self, root, num=None, mjd=None, **kw):
                return str(tmp_path / f"ap{root}-{num:08d}.fits")

        apexp = np.zeros(1, dtype=[("name", int), ("flavor", "U10")])
        apexp["name"] = 58190020
        apexp["flavor"] = "object"
        plan = {"apred_vers": "daily", "telescope": "apo25m", "mjd": 61381, "APEXP": apexp}
        for ch in "abc":
            (tmp_path / f"apR-{ch}-58190020.fits").write_text("")
        ap3d.ap3d("plan.yaml", plan_loader=lambda *a, **k: plan, load_factory=lambda **k: Load())
        hooks = {out.split("ap2D-")[1][0]: hook for out, hook in calls}
        assert hooks["a"] is None and hooks["c"] is None and callable(hooks["b"])
        calls.clear()
        ap3d.ap3d("plan.yaml", plan_loader=lambda *a, **k: plan, load_factory=lambda **k: Load(), qa=False)
        assert all(c[1] is None for c in calls)


# --------------------------------------------------------------------------
# slurm.queue_wait: streaming gather
# --------------------------------------------------------------------------

def _tstatus(ids):
    out = np.zeros(len(ids), dtype=[("task", int), ("node", int), ("proc", int), ("done", bool)])
    out["task"] = ids
    return out if len(ids) else []


@pytest.fixture
def fake_queue(monkeypatch):
    """queue_wait over 4 tasks: polls see tasks {1,2}, {1,2,3}; then the job
    ends with task 4 never completed (killed)."""
    polls = [[1, 2], [1, 2, 3], [1, 2, 3]]
    state = {"i": -1}

    def fake_status(label, key, jobid):
        state["i"] += 1
        return (0 if state["i"] >= 2 else 1), 4 - len(polls[min(state["i"], 2)]), 0

    monkeypatch.setattr(slurm.time, "sleep", lambda s: None)
    monkeypatch.setattr(slurm.dln, "readlines", lambda f: ["4"])
    monkeypatch.setattr(slurm, "status", fake_status)
    monkeypatch.setattr(slurm, "taskstatus", lambda label, key: _tstatus(polls[min(state["i"], 2)]))
    state_arr = np.zeros(1, dtype=[("JobID", "U30"), ("State", "U30"), ("ExitCode", "U20"), ("done", bool)])
    state_arr["ExitCode"] = "0:0"

    def fake_slurmstatus(label, jobid):
        out = state_arr.copy()
        out["done"] = state["i"] >= 2
        return out

    monkeypatch.setattr(slurm, "slurmstatus", fake_slurmstatus)
    return state


class TestQueueWait:
    def test_each_task_passed_on_once_including_unfinished(self, fake_queue):
        calls = []
        slurm.queue_wait("ap3d", "k", "1", sleeptime=0, verbose=False,
                         on_progress=calls.append, progress_interval=0)
        assert calls == [[1, 2], [3], [4]]

    def test_interval_batches_calls(self, fake_queue):
        calls = []
        slurm.queue_wait("ap3d", "k", "1", sleeptime=0, verbose=False,
                         on_progress=calls.append, progress_interval=1e9)
        assert calls == [[1, 2, 3, 4]]

    def test_callback_error_is_logged_and_wait_continues(self, fake_queue):
        calls = []

        def flaky(ids):
            calls.append(ids)
            if len(calls) == 1:
                raise RuntimeError("db down")

        slurm.queue_wait("ap3d", "k", "1", sleeptime=0, verbose=False,
                         on_progress=flaky, progress_interval=0)
        assert calls == [[1, 2], [3], [4]]

    def test_without_callback(self, fake_queue):
        slurm.queue_wait("ap3d", "k", "1", sleeptime=0, verbose=False)


# --------------------------------------------------------------------------
# apogeedrp: the ap3d gather
# --------------------------------------------------------------------------

@pytest.fixture
def apogeedrp(monkeypatch):
    # monitor.py/qa.py import mpl_toolkits.axes_grid1.colorbar, which newer
    # matplotlib removed; the production stack has it.
    try:
        importlib.import_module("mpl_toolkits.axes_grid1.colorbar")
    except ImportError:
        stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
        stub.colorbar = None
        monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    return importlib.import_module("apogee_drp.plan.apogeedrp")


class FakeDB:
    def __init__(self, columns):
        self.columns = columns
        self.ingested = []
        self.connection = self

    def cursor(self):
        db = self

        class Cur:
            def execute(self, sql):
                pass

            def fetchall(self):
                return [(c,) for c in db.columns]

            def close(self):
                pass

        return Cur()

    def ingest(self, table, cat):
        self.ingested.append((table, cat))

    def close(self):
        pass


BASE_COLUMNS = ["pk", "exposure_pk", "planfile", "apred_vers", "v_apred", "instrument", "telescope",
                "platetype", "mjd", "plate", "configid", "designid", "fieldid", "proctype", "pbskey",
                "checktime", "num", "success", "created"]


class TestCheckAP3D:
    @pytest.fixture
    def setup(self, apogeedrp, monkeypatch, tmp_path):
        class Load:
            def __init__(self, **kw):
                pass

            def cmjd(self, num):
                return "61381"

            def filename(self, root, num=None, mjd=None, **kw):
                return str(tmp_path / f"ap{root}-{num:08d}.fits")

        monkeypatch.setattr(apogeedrp.apload, "ApLoad", Load)

        def write(num, chips="abc", cards=None):
            for ch in chips:
                head = fits.Header({"V_APRED": "test"})
                if ch == "b" and cards:
                    for k, v in cards.items():
                        head[k] = v
                fits.PrimaryHDU(header=head).writeto(tmp_path / f"ap2D-{ch}-{num:08d}.fits")

        expinfo = np.zeros(3, dtype=[("num", int), ("pk", int)])
        expinfo["num"] = [101, 102, 103]
        expinfo["pk"] = [11, 12, 13]
        write(101, cards=check.qa_header_cards(16, 4.5))   # QA in header
        write(102)                                          # older ap2D, no QA cards
        write(103, chips="ab")                              # chip c missing
        return apogeedrp, expinfo

    def test_rows(self, setup, monkeypatch):
        apogeedrp, expinfo = setup
        fallback = []
        monkeypatch.setattr(check, "check_exposure",
                            lambda num, apred, telescope, **kw: fallback.append(num) or {"mask": 0, "flux": 9.0})
        db = FakeDB(BASE_COLUMNS + ["qa_mask", "qa_flux", "qa_okay"])
        chk = apogeedrp.check_ap3d(expinfo, "key", "daily", "apo25m", db=db)
        assert list(chk["exposure_pk"]) == [11, 12, 13]       # was every row = last pk
        assert list(chk["success"]) == [True, True, False]
        assert list(chk["qa_mask"]) == [16, 0, None]
        assert list(chk["qa_flux"]) == [4.5, 9.0, None]
        assert list(chk["qa_okay"]) == [False, True, None]
        assert fallback == [102]                              # only the ap2D without cards
        assert list(chk["v_apred"]) == ["test", "test", "test"]   # chip-b header readable
        assert list(chk["proctype"]) == ["AP3D"] * 3 and list(chk["mjd"]) == [61381] * 3
        (table, rows), = db.ingested
        assert table == "exposure_status" and "qa_mask" in rows.dtype.names and len(rows) == 3

    def test_table_without_qa_columns(self, setup, monkeypatch):
        apogeedrp, expinfo = setup
        monkeypatch.setattr(check, "check_exposure", lambda *a, **k: {"mask": 0, "flux": 1.0})
        db = FakeDB(BASE_COLUMNS)
        apogeedrp.check_ap3d(expinfo, "key", "daily", "apo25m", db=db)
        (table, rows), = db.ingested
        assert not set(apogeedrp.QA_STATUS_COLUMNS) & set(rows.dtype.names)

    def test_merge_orders_rows_and_fills_missing(self, setup, monkeypatch):
        apogeedrp, expinfo = setup
        monkeypatch.setattr(check, "check_exposure", lambda *a, **k: {"mask": 0, "flux": 1.0})
        db = FakeDB(BASE_COLUMNS)
        monkeypatch.setattr(apogeedrp.apogeedb, "DBSession", lambda: db)
        first = apogeedrp.check_ap3d(expinfo[[2]], "key", "daily", "apo25m", db=db)
        again = apogeedrp.check_ap3d(expinfo[[2]], "key", "daily", "apo25m", db=db)
        merged = apogeedrp._merge_ap3d_status(expinfo, [first, again], "key", "daily", "apo25m")
        assert list(merged["num"]) == [101, 102, 103]
        assert len(db.ingested) == 3          # 101 and 102 were checked at the end
