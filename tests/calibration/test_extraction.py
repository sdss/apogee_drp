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
    monkeypatch.setattr(lit, "build_psf", lambda *a, **k: None)
    seen = {}

    def run(load_, frameid_, outdir, **kwargs):
        seen["outdir"] = Path(outdir)
        # what ap2dproc writes with outdir: chip b's ap1D, 2D model, EPSF model
        for name in (f"ap1D-b-{frameid:08d}.fits", f"ap2Dmodel-b-{frameid:08d}.fits"):
            fits.PrimaryHDU(np.zeros((4, 4), np.float32)).writeto(Path(outdir) / name)
        return None, {1: np.zeros((2048, 2048), np.float32)}

    monkeypatch.setattr(lit, "_run_empirical_extraction", run)
    shape = (2048, 2048)
    monkeypatch.setattr(load, "frame", lambda *a, **k: {
        "flux": np.full(shape, 5.0), "mask": np.zeros(shape, np.uint16)}, raising=False)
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
