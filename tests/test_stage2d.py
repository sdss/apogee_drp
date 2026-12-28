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


def test_loadsteps_new_steps_and_old_names(monkeypatch):
    stub = types.ModuleType("mpl_toolkits.axes_grid1.colorbar")
    stub.colorbar = None
    monkeypatch.setitem(sys.modules, "mpl_toolkits.axes_grid1.colorbar", stub)
    from apogee_drp.plan import apogeedrp
    assert apogeedrp.loadsteps(None)[2:8] == ["3d", "psf", "2d", "cal", "calib1d", "visit"]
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
