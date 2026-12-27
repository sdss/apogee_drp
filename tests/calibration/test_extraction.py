"""The calibration builders' spectra (apred/cal/extraction.py, M5).

The flux, wave and FPI builders read the 2d step's ap1X; an extraction
with other settings goes to the builder's work directory under cal/ and is
removed afterwards; nothing else is written to the exposures directory.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import ap2d
from apogee_drp.apred.cal import extraction
from apogee_drp.apred.cal import littrow as lit


def _write_set(files, key, value=1.0, nhdu=4):
    for f in files:
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        hdus = [fits.PrimaryHDU(header=fits.Header({"R2DXKEY": key}))]
        hdus += [fits.ImageHDU(np.full((3, 5), value, np.float32)) for _ in range(nhdu - 1)]
        fits.HDUList(hdus).writeto(f, overwrite=True)


@pytest.fixture
def fake_extract(monkeypatch):
    """ap2d.extract writing ap1X files with the key, recording each call."""
    calls = []

    def extract(num, load, recipe, outdir=None, clobber=False, unlock=False,
                remove_ap1d=True, compress=True):
        key = ap2d.extraction_key(recipe["psfid"], recipe["modelpsf"], recipe["exttype"])
        if outdir is None:
            files = extraction.stage_ap1x_files(load, num)
        else:
            files = [os.path.join(outdir, os.path.basename(f))
                     for f in extraction.stage_ap1x_files(load, num)]
        status = "success"
        if outdir is None and not clobber and extraction._key_of(files) == key:
            status = "skipped"
        else:
            _write_set(files, key, value=2.0)
        calls.append(dict(num=num, recipe=dict(recipe), outdir=outdir, clobber=clobber,
                          remove_ap1d=remove_ap1d, compress=compress, status=status))
        return {"status": status, "reason": "", "files": files, "key": key}

    monkeypatch.setattr(ap2d, "extract", extract)
    return calls


def test_builder_recipe_as_process(tmp_load, monkeypatch):
    load = tmp_load
    # The given PSF, with or without a model PSF
    assert extraction.builder_recipe(load, 58190013, psfid=58190010) == \
        {"psfid": 58190010, "modelpsf": None, "exttype": 4}
    assert extraction.builder_recipe(load, 58190013, psfid=58190010, modelpsf="mp-1-39870034") == \
        {"psfid": 58190010, "modelpsf": "mp-1-39870034", "exttype": 5}
    # No PSF: the nearest apPSF of the day, else the model PSF's dense PSF
    monkeypatch.setattr(extraction, "nearest_night_psf", lambda load, num: 58190007)
    assert extraction.builder_recipe(load, 58190013, modelpsf="39870034")["psfid"] == 58190007
    monkeypatch.setattr(extraction, "nearest_night_psf", lambda load, num: None)
    assert extraction.builder_recipe(load, 58190013, modelpsf="39870034") == \
        {"psfid": 39870034, "modelpsf": "39870034", "exttype": 5}
    with pytest.raises(ValueError, match="No PSF"):
        extraction.builder_recipe(load, 58190013)


def test_work_directory_under_cal(tmp_load, tmp_path):
    wd = extraction.work_directory(tmp_load, "flux", 58190013)
    assert str(wd).startswith(str(tmp_path))
    assert wd.parts[-5:] == ("cal", "apogee-n", "flux", "work", "58190013")


def test_ap1x_made_in_the_exposures_directory_when_missing(tmp_load, fake_extract):
    load = tmp_load
    with extraction.BuilderSpectra(load, "flux", 58190013) as builder:
        files = builder.ap1x([58190013], psfid=58190010)
        assert files[58190013] == extraction.stage_ap1x_files(load, 58190013)
        assert fake_extract[0]["outdir"] is None
        assert fake_extract[0]["remove_ap1d"] is True
        assert not builder.used_workdir
    assert all(os.path.exists(f) for f in files[58190013])


def test_ap1x_one_psf_for_the_list(tmp_load, fake_extract, monkeypatch):
    # As process() did: the PSF nearest the first exposure, for all of them
    monkeypatch.setattr(extraction, "nearest_night_psf",
                        lambda load, num: 58190003 if num < 58190050 else 58190069)
    with extraction.BuilderSpectra(tmp_load, "fpi", 58190009) as builder:
        builder.ap1x([58190009, 58190079], modelpsf="53550048-53570003")
    assert [c["recipe"]["psfid"] for c in fake_extract] == [58190003, 58190003]
    assert all(c["recipe"]["exttype"] == 5 for c in fake_extract)


def test_ap1x_reused_when_up_to_date(tmp_load, fake_extract):
    load = tmp_load
    key = ap2d.extraction_key(58190010, None, 4)
    stage = extraction.stage_ap1x_files(load, 58190013)
    _write_set(stage, key)
    with extraction.BuilderSpectra(load, "flux", 58190013) as builder:
        files = builder.ap1x(58190013, psfid=58190010)
    assert files[58190013] == stage
    assert fake_extract[0]["status"] == "skipped"
    assert fits.getdata(stage[0], 1)[0, 0] == 1.0          # not rewritten


def test_other_settings_go_to_the_work_directory(tmp_load, fake_extract):
    load = tmp_load
    stage = extraction.stage_ap1x_files(load, 58190004)
    _write_set(stage, "some-other-key")
    builder = extraction.BuilderSpectra(load, "wave", 58190004)
    with builder:
        files = builder.ap1x([58190004], psfid=58190010)[58190004]
        assert builder.used_workdir
        assert all(Path(f).parent == builder.workdir for f in files)
        assert fake_extract[0]["remove_ap1d"] is False and fake_extract[0]["compress"] is False
        assert extraction.read_spectrum(files)["b"]["flux"][0, 0] == 2.0
    # The stage's ap1X is untouched, the work directory removed
    assert all(fits.getheader(f, 0)["R2DXKEY"] == "some-other-key" for f in stage)
    assert not builder.workdir.exists()
    assert not builder.workdir.parent.exists()


def test_failed_extraction_raises(tmp_load, monkeypatch):
    monkeypatch.setattr(ap2d, "extract", lambda *a, **k: {
        "status": "missing_input", "reason": "no apPSF", "files": [], "key": ""})
    with extraction.BuilderSpectra(tmp_load, "fpi", 58190009) as builder:
        with pytest.raises(RuntimeError, match="missing_input no apPSF"):
            builder.ap1x([58190009], psfid=58190010)


def test_uncalibrated_files_prefers_ap1x(tmp_load):
    load = tmp_load
    num = 58190004
    assert extraction.uncalibrated_files(load, num) is None
    assert extraction.uncalibrated_frame(load, num) == 0
    oned = [str(load.filename("1D", num=num, chip=c)) for c in "abc"]
    _write_set(oned, "")
    assert extraction.uncalibrated_files(load, num) == oned
    stage = extraction.stage_ap1x_files(load, num)
    _write_set(stage, "k", value=3.0)
    assert extraction.uncalibrated_files(load, num) == stage
    frame = extraction.uncalibrated_frame(load, num)
    assert frame["c"][1].data[0, 0] == 3.0


def test_dailylsf_reads_ap1x_else_ap1d(tmp_load):
    from apogee_drp.apred.cal import dailylsf
    load = tmp_load
    num = 58190009
    oned = dailylsf._triplet(load, "1D", num)
    assert dailylsf._spectrum_files(load, num) == oned        # neither: the ap1D names
    stage = extraction.stage_ap1x_files(load, num)
    _write_set(stage, "k")
    assert dailylsf._spectrum_files(load, num) == stage


def test_littrow_extracts_into_its_work_directory(monkeypatch, tmp_load):
    load = tmp_load
    frameid = 13400052
    monkeypatch.setattr(lit.apload, "ApLoad", lambda **kwargs: load)
    def psf(*a, work=None, **k):
        # build_psf(work=...): the exposure's ap2D, made in the work directory
        work.workdir.mkdir(parents=True, exist_ok=True)
        for name in work.twod_files(frameid):
            fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(np.zeros((4, 4), np.float32))
                                                for _ in range(3)]).writeto(name)
    monkeypatch.setattr(lit, "build_psf", psf)
    seen = {}

    def run(load_, frameid_, outdir, **kwargs):
        seen["outdir"] = Path(outdir)
        # what ap2dproc writes with outdir: chip b's ap1D, 2D model, EPSF model
        for name in (f"ap1D-b-{frameid:08d}.fits", f"ap2Dmodel-b-{frameid:08d}.fits"):
            fits.PrimaryHDU(np.zeros((4, 4), np.float32)).writeto(Path(outdir) / name)
        return None, {1: np.zeros((2048, 2048), np.float32)}

    monkeypatch.setattr(lit, "_run_empirical_extraction", run)
    shape = (2048, 2048)
    monkeypatch.setattr(load, "frame", lambda *a, **k: pytest.fail(
        "the exposures directory's ap2D must not be read"), raising=False)
    monkeypatch.setattr(lit, "subtract_scattered_light", lambda image: (image, 5.0))
    monkeypatch.setattr(lit, "make_littrow_mask",
                        lambda *a, **k: np.zeros(shape, dtype=np.int16))
    # A stage file of the same exposure in the exposures directory: left alone
    expfile = Path(load.filename("1D", num=frameid, chip="b"))
    expfile.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU().writeto(expfile)
    lit.build_littrow(frameid, sparseid=4)
    output = Path(load.product_files("littrow", frameid)[0])
    assert output.is_file()
    assert seen["outdir"] == extraction.work_directory(load, "littrow", frameid)
    assert not seen["outdir"].exists()
    # The extraction files are kept beside the mask (keep_auxiliary), as before
    assert (output.parent / f"ap1D-b-{frameid:08d}.fits").is_file()
    assert (output.parent / f"ap2Dmodel-b-{frameid:08d}.fits").is_file()
    assert expfile.is_file()
    # The ap2D stays out of both the littrow directory and the exposures directory
    assert not list(output.parent.glob("ap2D-*"))
    assert not Path(load.filename("2D", num=frameid, chip="b")).exists()


# -- M5b: master builders' 3D in the work directory --------------------------

def _fake_process_file(calls):
    def process_file(raw, output, **kwargs):
        calls.append((raw, output, kwargs))
        _write_set([output], "", value=7.0)
    return process_file


def test_process_exposures_outdir(tmp_load, monkeypatch, tmp_path):
    from apogee_drp.apred import ap3d
    calls = []
    monkeypatch.setattr(ap3d, "process_file", _fake_process_file(calls))
    out = tmp_path / "w"
    ap3d.process_exposures([58190013], load=tmp_load, outdir=out, nfowler=1)
    assert [Path(c[1]).parent for c in calls] == [out] * 3
    assert [Path(c[1]).name for c in calls] == [
        Path(tmp_load.filename("2D", num=58190013, chip=c)).name for c in "abc"]


def test_master_3d_goes_to_the_work_directory_afresh(tmp_load, monkeypatch):
    from apogee_drp.apred import ap3d
    calls = []
    monkeypatch.setattr(ap3d, "process_file", _fake_process_file(calls))
    load = tmp_load
    # The stage's ap2D in the exposures directory: neither read nor replaced
    stage = [load.filename("2D", num=58190013, chip=c) for c in "abc"]
    _write_set(stage, "", value=1.0)
    with extraction.BuilderSpectra(load, "flat", 58190013) as work:
        # A stale work directory from an interrupted build is cleared
        assert not work.workdir.exists()
        files = work.ap3d([58190013], darkid=None, nfowler=1, overwrite=False)
        assert files[58190013] == work.twod_files(58190013)
        assert all(Path(f).parent == work.workdir for f in files[58190013])
        assert calls[0][2]["overwrite"] is True
        assert work.frame(58190013)["b"]["flux"][0, 0] == 7.0
        assert work.frame(58190013, chip="a")["flux"][0, 0] == 7.0
    assert not work.workdir.exists()
    assert all(fits.getdata(f, 1)[0, 0] == 1.0 for f in stage)


def test_stale_work_directory_is_cleared(tmp_load):
    workdir = extraction.work_directory(tmp_load, "sparse", 12)
    workdir.mkdir(parents=True)
    (workdir / "ap2D-a-00000012.fits").write_bytes(b"old")
    with extraction.BuilderSpectra(tmp_load, "sparse", 12) as work:
        assert not work.workdir.exists()


def test_process3d_passes_outdir_settings_and_the_darks_bpm(tmp_load, monkeypatch):
    from apogee_drp.apred import ap3d as ap3d_module
    seen = {}
    monkeypatch.setattr(ap3d_module, "process_exposures",
                        lambda nums, **kw: seen.update(nums=nums, **kw))
    with extraction.BuilderSpectra(tmp_load, "persist", 99) as work:
        work.process3d([10, 20], darkid=3, cmjd=60000,
                       settings=extraction.PERSIST_3D, clobber=False)
        assert seen["outdir"] == work.workdir
    assert seen["nums"] == [10, 20]
    assert seen["overwrite"] is True and "clobber" not in seen
    assert seen["darkid"] == 3 and seen["bpmid"] == 3 and seen["mjd"] == 60000
    assert seen["settings"] is extraction.PERSIST_3D


def test_private_reads_the_work_directory_ap2d(tmp_load, monkeypatch):
    from apogee_drp.apred import ap2d as ap2d_module
    seen = {}

    def ap2dproc(inpfile, psffile, outdir=None, **kw):
        seen["inpfile"] = inpfile
        for c in "abc":
            fits.PrimaryHDU().writeto(Path(outdir) / f"ap1D-{c}-{58190004:08d}.fits")
    monkeypatch.setattr(ap2d_module, "ap2dproc", ap2dproc)
    with extraction.BuilderSpectra(tmp_load, "wave", 58190004) as work:
        work.workdir.mkdir(parents=True)
        _write_set(work.twod_files(58190004), "")
        files = work.private([58190004], psfid=58190003)
        assert Path(seen["inpfile"]).parent == work.workdir
        assert all(Path(f).parent == work.workdir for f in files[58190004])


def test_build_wave_private_leaves_the_exposures_directory_alone(monkeypatch, tmp_load):
    from apogee_drp.apred.cal import wavecal as wv
    from apogee_drp.apred import wave as wave_module
    load = tmp_load
    monkeypatch.setattr(wv.apload, "ApLoad", lambda **kwargs: load)
    seen = {}
    monkeypatch.setattr(extraction.BuilderSpectra, "process3d",
                        lambda self, nums, **kw: seen.update(p3d=(list(nums), kw)))
    monkeypatch.setattr(extraction.BuilderSpectra, "ap1x",
                        lambda *a, **k: pytest.fail("no stage ap1X for a master"))
    monkeypatch.setattr(extraction, "nearest_night_psf", lambda load, num: 58190003)

    def private(self, nums, **kw):
        seen["private"] = kw
        return {n: [str(self.workdir / f"ap1D-{c}-{n:08d}.fits") for c in "abc"] for n in nums}
    monkeypatch.setattr(extraction.BuilderSpectra, "private", private)
    monkeypatch.setattr(wv, "_check_arc", lambda load, frame, work=None:
                        (work is not None, "checked the work ap2D"))

    def wavecal(frames, **kw):
        seen["wavecal"] = kw
        for f in frames:
            p = Path(wv._lines_file(load, f))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"lines")
    monkeypatch.setattr(wave_module, "wavecal", wavecal)
    wv.build_wave([58190004, 58190005], modelpsf="53550048-53570003", darkid=1,
                  flatid=2, nofit=True, private=True)
    assert seen["p3d"] == ([58190004, 58190005], {"darkid": 1, "flatid": 2})
    assert seen["private"] == {"psfid": 58190003, "modelpsf": "53550048-53570003"}
    work = extraction.work_directory(load, "wave", 58190004)
    assert seen["wavecal"]["twod"][58190005] == str(work / "ap2D-b-58190005.fits")
    assert not work.exists()
    assert not os.path.exists(os.path.dirname(load.filename("1D", num=58190004)))
