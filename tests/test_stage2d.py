"""The 2D stage's driver steps (plan/stage2d.py): 2d, calib1d, recipe records."""

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from apogee_drp.apred import ap2d, calib1d
from apogee_drp.plan import recipe as rr
from apogee_drp.plan import stage2d


class FakeLoad:
    apred = "daily"
    telescope = "apo25m"
    instrument = "apogee-n"
    prefix = "ap"
    fz_write = ("1X",)

    def __init__(self, root):
        self.root = Path(root)

    def cmjd(self, num):
        return "60000"

    def filename(self, root, num=0, mjd=None, chip=None, **kw):
        tag = f"-{chip}" if chip else ""
        return str(self.root / "exposures" / "apogee-n" / "60000" / f"ap{root}{tag}-{int(num):08d}.fits")


def rec(num, **kw):
    base = dict(num=num, mjd=60000, telescope="apo25m", apred_vers="daily", exptype="OBJECT",
                category="object", extract=True, psfid=50, modelpsf=None, exttype=4,
                fluxid=60, waveid=60000, fpiid=None, shift_method="sky")
    base.update(kw)
    return rr.Recipe(**base)


def write_ap1x(load, r):
    key = ap2d.extraction_key(r.psfid, r.modelpsf, r.exttype)
    for f in stage2d.ap1x_files(load, r.num):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        fits.PrimaryHDU(header=fits.Header({"R2DXKEY": key})).writeto(f, overwrite=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    load = FakeLoad(tmp_path)
    recipes = [rec(101), rec(102), rec(103, psfid=None, reason="no PSF"),
               rec(104, extract=False, category="dark", exptype="DARK"),
               rec(105, waveid=None)]
    monkeypatch.setattr(stage2d, "night_recipes", lambda load, mjd, logger=None: (recipes, [], None))
    monkeypatch.setattr(stage2d, "ingest_status", lambda *a, **k: None)
    # (status_rows takes the AP3D row layout from apogeedrp, which imports
    #  plotting modules this environment lacks)
    monkeypatch.setattr(stage2d, "status_rows", lambda *a, **k: [])
    monkeypatch.setattr(stage2d, "ingest_recipes", lambda *a, **k: False)
    submitted = []

    def submit(tasks, label, slurmpars, logger):
        submitted.append((label, list(tasks["cmd"])))
        return "key1"
    return load, recipes, submitted, submit


def test_run2d_extracts_exposures_with_a_psf_and_no_current_ap1x(env):
    load, recipes, submitted, submit = env
    write_ap1x(load, recipes[1])          # 102 is up to date
    out = stage2d.run2d(load, [60000], {"ppn": 4}, submit=submit)
    label, cmds = submitted[0]
    assert label == "ap2d"
    assert [c.split()[2] for c in cmds] == ["101", "105"]
    assert all("--substeps 2d" in c and "--recipefile" in c for c in cmds)
    assert stage2d.recipe_file(load, 60000) in cmds[0]
    # The record of the night, with the 2d part
    record = yaml.safe_load(open(stage2d.recipe_file(load, 60000)))
    assert [r["num"] for r in record["2d"]["recipes"]] == [101, 102, 103, 104, 105]
    # Status: the exposures to extract (dark excluded); 102 has its ap1X
    assert list(out["num"]) == [101, 102, 103, 105]
    assert list(out["success"]) == [False, True, False, False]
    assert list(out["ran"]) == [True, False, False, True]


def test_run2d_clobber_reextracts(env):
    load, recipes, submitted, submit = env
    write_ap1x(load, recipes[1])
    stage2d.run2d(load, [60000], {"ppn": 4}, submit=submit, clobber=True)
    assert [c.split()[2] for c in submitted[0][1]] == ["101", "102", "105"]
    assert all(c.endswith("--clobber") for c in submitted[0][1])


def test_changed_psf_means_reextraction(env):
    load, recipes, submitted, submit = env
    write_ap1x(load, rec(101, psfid=49))  # extracted with another PSF
    assert not stage2d.extraction_current(load, recipes[0])
    write_ap1x(load, recipes[0])
    assert stage2d.extraction_current(load, recipes[0])


def test_runcalib1d_groups_exposures_by_calibration(env, monkeypatch):
    load, recipes, submitted, submit = env
    for r in recipes:
        if r.extract and r.psfid:
            write_ap1x(load, r)
    recipes.append(rec(106, fluxid=61))   # another apFlux: its own task
    write_ap1x(load, recipes[-1])
    out = stage2d.runcalib1d(load, [60000], {"ppn": 4}, submit=submit)
    label, cmds = submitted[0]
    assert label == "calib1d"
    nums = sorted(c.split("--num ")[1].split(" --apred")[0] for c in cmds)
    # 101, 102 share one; 105 has no waveid (not calibrated); 106 alone
    assert nums == ["101 102", "106"]
    assert all("--substeps calib1d" in c and "--recipefile" in c for c in cmds)
    assert list(out["num"]) == [101, 102, 103, 105, 106]
    record = yaml.safe_load(open(stage2d.recipe_file(load, 60000)))
    assert "calib1d" in record


def test_runcalib1d_splits_large_groups(env):
    load, recipes, submitted, submit = env
    recipes[:] = [rec(200 + i) for i in range(7)]
    for r in recipes:
        write_ap1x(load, r)
    stage2d.runcalib1d(load, [60000], {"ppn": 4}, submit=submit, pertask=3)
    assert [len(c.split("--num ")[1].split(" --apred")[0].split()) for c in submitted[0][1]] == [3, 3, 1]


def test_current_ap1d_is_not_recalibrated(env):
    load, recipes, submitted, submit = env
    r = recipes[0]
    write_ap1x(load, r)
    key = calib1d.calibration_key(fluxid=60, waveid=60000, fpiid=0, shift="sky")
    for f in stage2d.ap1d_files(load, r.num):
        fits.PrimaryHDU(header=fits.Header({"CALBKEY": key})).writeto(f, overwrite=True)
    assert stage2d.calibration_current(load, r)
    assert not stage2d.calibration_current(load, rec(101, waveid=59999))


@pytest.mark.parametrize("planned,used", [("fpi", "auto"), ("sky", "sky"), ("none", "none")])
def test_a_planned_fpi_shift_is_decided_per_exposure(planned, used):
    assert stage2d.task_shift(rec(1, shift_method=planned)) == used


def test_recipe_rows_have_the_parts_columns(tmp_path, monkeypatch):
    load = FakeLoad(tmp_path)
    rows2d = stage2d.recipe_rows(load, [rec(101, modelpsf="40-50", exttype=5)], "2d")
    assert "fluxid" not in rows2d.colnames
    assert rows2d["extraction_key"][0] == ap2d.extraction_key(50, "40-50", 5)
    rows1d = stage2d.recipe_rows(load, [rec(101, shift_method="fpi", fpiid=70)], "calib1d")
    assert rows1d["calibration_key"][0] == calib1d.calibration_key(
        fluxid=60, waveid=60000, fpiid=70, shift="auto")


def test_calib1d_results_go_into_the_recipe_rows(tmp_path):
    load = FakeLoad(tmp_path)
    r1, r2 = rec(101, shift_method="fpi", fpiid=70), rec(102)
    for f in stage2d.ap1d_files(load, 101):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        fits.PrimaryHDU(header=fits.Header({"WSHIFT": "fpi", "WSHIFTOK": True,
                                            "FPIFLUX": 64.5, "FPISKY": -0.012})).writeto(f)
    res = {101: stage2d.calib1d_result(load, r1), 102: stage2d.calib1d_result(load, r2)}
    assert res[102] is None
    assert res[101]["shift_used"] == "fpi" and res[101]["shift_ok"] is True
    assert res[101]["fpiflux"] == 64.5 and res[101]["fpisky"] == -0.012
    assert res[101]["calibrated_time"]
    rows = stage2d.recipe_rows(load, [r1, r2], "calib1d", results=res)
    for k in stage2d.RECIPE_RESULT:
        assert k in rows.colnames
    assert rows["shift_used"][0] == "fpi" and rows["fpisky"][0] == pytest.approx(-0.012)
    # no ap1D: NULL (masked) results
    assert np.ma.is_masked(rows["fpisky"][1]) and np.ma.is_masked(rows["shift_used"][1])


def _visit(plate, ims, sky=(), configid="7", designid="8", fieldid="9"):
    return rr.Visit(index=0, plate=plate, plateid=str(plate), configid=configid, designid=designid,
                    fieldid=fieldid, ims=list(ims), sky=list(sky), pluggroup=1, ownpluggroup=1)


def test_visit_plans_from_the_recipes(tmp_path):
    load = FakeLoad(tmp_path)
    recs = [rec(101, plan="visit", psfid=50, fluxid=60, waveid=60000, fpiid=70, shift_method="fpi"),
            rec(102, plan="visit", psfid=50, fluxid=60, waveid=60000, fpiid=70),
            rec(103, plan="visit"),
            rec(104, plan="sky", psfid=51, fluxid=61)]
    visits = [_visit(28742, [101, 102, 103], sky=[104])]
    have = lambda r: int(r.num) != 103          # 103 has no ap1D
    out = stage2d.visit_plan_args(load, 60000, recs, visits, have_ap1d=have)
    assert len(out) == 2
    (vis, left), (sky, skyleft) = out
    assert vis["ims"] == [101, 102] and left == [103]
    assert vis["plate"] == 28742 and vis["psfid"] == 50 and vis["fluxid"] == 60
    assert vis["waveid"] == "60000" and vis["fpi"] == "70" and vis["fps"] is True
    assert vis["modelpsf"] is True and vis["force"] is True
    assert (vis["configid"], vis["designid"], vis["fieldid"]) == ("7", "8", "9")
    assert sky["sky"] is True and sky["ims"] == [104] and sky["psfid"] == 51 and "fpi" not in sky
    # A visit with no ap1D at all gets no plan
    out = stage2d.visit_plan_args(load, 60000, recs, visits, have_ap1d=lambda r: False)
    assert out == []


def test_write_visit_plans_loads_clean_names(tmp_path, monkeypatch):
    """The plan names given to the database are the written files (no newline
    from writing the .plans list), and a sky plan has its own name."""
    stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
    stub.colorbar = None
    monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    from apogee_drp.plan import mkplan, apogeedrp
    load = FakeLoad(tmp_path)
    monkeypatch.setenv("APOGEE_REDUX", str(tmp_path / "redux"))
    recs = [rec(101, plan="visit", psfid=50, fluxid=60), rec(102, plan="visit", psfid=50, fluxid=60),
            rec(104, plan="sky", psfid=51, fluxid=61)]
    visits = [_visit(28740, [101, 102], sky=[104]), ]

    def fake_mkplan(ims, plate, mjd, psfid, fluxid, sky=False, **kw):
        f = tmp_path / ("apPlan-%d-%d%s.yaml" % (plate, mjd, "sky" if sky else ""))
        f.write_text("x")
        return str(f)
    loaded = []
    monkeypatch.setattr(mkplan, "mkplan", fake_mkplan)
    monkeypatch.setattr(apogeedrp, "dbload_plans", lambda pf, key: loaded.extend(pf))
    monkeypatch.setattr(stage2d, "visit_plan_args",
                        lambda *a, **k: [({"ims": [101, 102], "plate": 28740, "mjd": 61381, "psfid": 50,
                                           "fluxid": 60}, []),
                                         ({"ims": [104], "plate": 28740, "mjd": 61381, "psfid": 51,
                                           "fluxid": 61, "sky": True}, [])])
    pf = stage2d.write_visit_plans(load, 61381, pbskey="k", recipes=recs, visits=visits)
    assert loaded == pf and all(os.path.exists(f) for f in loaded)
    assert [os.path.basename(f) for f in pf] == ["apPlan-28740-61381.yaml", "apPlan-28740-61381sky.yaml"]
    lst = (tmp_path / "redux" / load.apred / "log" / load.telescope[:3] / "plans" / "61381.plans").read_text()
    assert lst.split() == pf


def test_plate_era_plans_have_no_fps_keys(tmp_path):
    load = FakeLoad(tmp_path)
    recs = [rec(101, mjd=59000, plan="visit")]
    out = stage2d.visit_plan_args(load, 59000, recs, [_visit(15009, [101], designid="None")],
                                  have_ap1d=lambda r: True)
    d = out[0][0]
    assert d["fps"] is False and "modelpsf" not in d and "configid" not in d
    assert "designid" not in d and d["fieldid"] == "9"


def test_loadsteps_new_steps_and_old_names(monkeypatch):
    stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
    stub.colorbar = None
    monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    from apogee_drp.plan import apogeedrp
    assert apogeedrp.loadsteps(None)[2:9] == ["hist", "3d", "psf", "2d", "cal", "calib1d", "visit"]
    assert apogeedrp.loadsteps("apred") == ["2d", "calib1d", "visit"]
    assert apogeedrp.loadsteps("plan") == ["visit"]
    assert apogeedrp.loadsteps("3d-apred") == ["3d", "psf", "2d", "cal", "calib1d", "visit"]
    with pytest.raises(ValueError):
        apogeedrp.loadsteps("bogus")


def test_status_rows(tmp_path, monkeypatch):
    stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
    stub.colorbar = None
    monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    load = FakeLoad(tmp_path)
    rows = stage2d.status_rows(load, [rec(101, configid="123"), rec(102)], "CALIB1D", "k", [True, False])
    assert list(rows["num"]) == [101, 102]
    assert list(rows["proctype"]) == ["CALIB1D", "CALIB1D"]
    assert list(rows["success"]) == [True, False]
    assert rows["configid"][0] == "123"
    assert rows["planfile"][0].endswith("apRecipe-60000.yaml")


def test_night_recipes_reads_the_night_calibration_list(tmp_path, monkeypatch):
    # night_recipes itself (not mocked): the cal list comes from cal.index.getcal
    from apogee_drp.apred.cal import index
    from apogee_drp.plan import apogeedrp
    expinfo = np.zeros(1, dtype=[("num", int), ("exptype", "U10")])
    seen = {}
    monkeypatch.setenv("APOGEE_DRP_DIR", str(tmp_path))
    monkeypatch.setattr(apogeedrp, "getexpinfo", lambda load, mjds, logger=None, verbose=False: expinfo)
    monkeypatch.setattr(stage2d, "night_okay", lambda load, expinfo, db=None, logger=None: np.ones(1, bool))
    monkeypatch.setattr(index, "getcal", lambda calfile, mjd: seen.setdefault("getcal", (calfile, mjd)) and {"dark": 1})

    def resolve(expinfo, okay, mjd, telescope, apred, products, caldata, dailylsf_on=True):
        seen["caldata"] = caldata
        return ["recipe"], ["visit"]

    monkeypatch.setattr(stage2d.reciperules, "resolve_night", resolve)
    recipes, visits, out = stage2d.night_recipes(FakeLoad(tmp_path), 60000)
    assert (recipes, visits) == (["recipe"], ["visit"])
    assert seen["getcal"] == (str(tmp_path) + "/data/cal/apogee-n.par", 60000)
    assert seen["caldata"] == {"dark": 1}
def test_qa_cal_and_dark_lists_from_the_recipe_record(tmp_path, monkeypatch):
    stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
    stub.colorbar = None
    monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    qa = pytest.importorskip("apogee_drp.apred.qa")
    load = FakeLoad(tmp_path)
    assert qa.cal_dark_exposures(load, 60000) == (None, None)
    recs = [rec(3, category="cal", exptype="QUARTZFLAT"), rec(4, category="cal", exptype="ARCLAMP"),
            rec(2, category="dark", exptype="DARK", extract=False),
            rec(74, category="bad", exptype="DARK", extract=False), rec(20)]
    stage2d.save_recipes(load, 60000, recs, "calib1d")
    assert qa.cal_dark_exposures(load, 60000) == ([3, 4], [2])
