"""Tests for the shared numbered wavelength-calibration builders."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import ap3d as ap3d_module
from apogee_drp.apred import wave as wave_module
from apogee_drp.apred import makecal
from apogee_drp.apred.cal import utils as cal_utils
from apogee_drp.apred.cal import wavecal as wv


class FakeLoad:
    apred = "daily"
    telescope = "apo25m"
    instrument = "apogee-n"

    def __init__(self, root):
        self.root = Path(root)
        self.delete_calls = []

    def filename(self, kind, num=None, chip=None, directory=False, **kwargs):
        root = self.root / kind
        if directory:
            return str(root)
        infix = f"-{chip}" if chip is not None else ""
        return str(root / f"ap{kind}{infix}-{int(num):08d}.fits")

    def cmjd(self, number): return 60000

    def product_files(self, product, name):
        assert product in ("wave", "multiwave", "dailywave")
        return [self.filename("Wave", num=name, chip=chip) for chip in "abc"]

    def product_exists(self, product, name):
        return all(
            Path(filename).is_file() and Path(filename).stat().st_size > 0
            for filename in self.product_files(product, name)
        )

    def product_delete(self, product, name, **kwargs):
        self.delete_calls.append((product, name, kwargs))
        for filename in self.product_files(product, name):
            path = Path(filename)
            if path.exists() or path.is_symlink():
                path.unlink()

    def frame(self, number, chip=None, **kwargs):
        chips = ("a", "b", "c") if chip is None else (chip,)
        frames = {}
        for current_chip in chips:
            filename = self.filename(
                "2D", num=number, chip=current_chip)
            with fits.open(filename, memmap=False) as hdus:
                frames[current_chip] = {
                    "header": hdus[0].header.copy(),
                    "flux": np.asarray(hdus[1].data).copy(),
                    "err": np.asarray(hdus[2].data).copy(),
                    "mask": np.asarray(hdus[3].data).copy(),
                }
        return frames if chip is None else frames[chip]


def test_product_files(tmp_path):
    files = FakeLoad(tmp_path).product_files("wave", 123)
    assert len(files) == 3
    assert files[0].endswith("apWave-a-00000123.fits")


def test_obsolete_product_filename_and_load_helpers_are_removed():
    assert not hasattr(wv, "product_files")
    assert not hasattr(wv, "_chip_filename")
    assert not hasattr(wv, "_make_load")
    assert not hasattr(wv, "_complete")
    assert not hasattr(wv, "_process_frames")
    assert not hasattr(wv, "_run_wavecal")
    assert not hasattr(wv, "_run_dailywave")


@pytest.mark.parametrize("lamp,center,threshold", [
    ("LAMPUNE", 1452, 40), ("LAMPTHAR", 1566, 1000), (None, 1000, 10)])
def test_arc_flux_metric_uses_spectral_columns(lamp, center, threshold):
    image = np.zeros((16, 1800))
    image[:, center] = threshold * 2
    header = fits.Header({"NREAD": 2})
    if lamp: header[lamp] = 1
    metric, required = wv.arc_flux_metric(image, header, smooth_width=1)
    assert metric == pytest.approx(threshold * 8)
    assert required == threshold


def test_arc_flux_metric_validates_input():
    with pytest.raises(ValueError, match="two-dimensional"):
        wv.arc_flux_metric(np.ones(4), {"NREAD": 1})
    with pytest.raises(ValueError, match="NREAD"):
        wv.arc_flux_metric(np.ones((8, 1800)), {})


def patch_common(monkeypatch, tmp_path):
    load = FakeLoad(tmp_path)
    monkeypatch.setattr(wv.apload, "ApLoad", lambda **kwargs: load)
    locks = []
    monkeypatch.setattr(cal_utils.lock, "lock",
                        lambda *args, **kwargs: locks.append((args, kwargs)))
    process_calls = []
    monkeypatch.setattr(
        ap3d_module,
        "process_exposures",
        lambda *args, **kwargs: process_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(wv, "_check_arc", lambda load, frame, work=None: (True, "okay"))

    class FakeBuilder:
        """The arcs' ap1X: records the call."""
        def __init__(self, load_, product, name, **kwargs):
            process_calls.append((("ap1x", product, name), kwargs))
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def ap1x(self, nums, **kwargs):
            process_calls.append((("ap1x-call", list(nums)), kwargs))
            return {int(n): [f"ap1X-{c}-{n}" for c in "abc"] for n in nums}

    monkeypatch.setattr(wv, "BuilderSpectra", FakeBuilder)
    return load, locks, process_calls


def write_products(load, number, product="wave"):
    for filename in load.product_files(product, number):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(b"wave")


def test_build_wave_workflow(monkeypatch, tmp_path):
    load, locks, process_calls = patch_common(monkeypatch, tmp_path)
    calls = []
    def run(frames, **kwargs):
        calls.append((frames, kwargs)); write_products(load, kwargs["name"])
    monkeypatch.setattr(wave_module, "wavecal", run)
    assert wv.build_wave(
        [123, 124], name=123, psfid=50, verbose=True) is None
    # 3D as before, then the arcs' ap1X with the PSF, read by wavecal
    assert process_calls[0][0] == ("ap1x", "wave", 123)
    assert process_calls[1][0] == ([123, 124],)
    assert process_calls[1][1]["load"] is load
    assert process_calls[1][1]["settings"].up_the_ramp is True
    assert process_calls[1][1]["bpmid"] == process_calls[1][1]["darkid"]
    assert process_calls[1][1]["overwrite"] is False
    assert process_calls[2] == (("ap1x-call", [123, 124]), {"psfid": 50, "modelpsf": None})
    assert calls[0][1]["spectra"][124] == ["ap1X-a-124", "ap1X-b-124", "ap1X-c-124"]
    assert calls[0][0] == [123, 124]
    np.testing.assert_array_equal(calls[0][1]["rows"], np.arange(300))
    assert calls[0][1]["name"] == 123
    assert calls[0][1]["inst"] == "apogee-n"
    assert calls[0][1]["vers"] == "daily"
    assert calls[0][1]["dependencies"] is True
    assert locks[-1][1] == {"clear": True}


def test_build_wave_drops_low_flux_member(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(wv, "_check_arc",
                        lambda load, frame, work=None: (frame == 124, str(frame)))
    calls = []
    monkeypatch.setattr(wave_module, "wavecal",
                        lambda frames, **kwargs: (calls.append(frames), write_products(load, 123)))
    wv.build_wave([123, 124], psfid=50)
    assert calls == [[124]]


def test_build_wave_nofit_verifies_lines(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    def run(frames, **kwargs):
        for frame in frames:
            filename = Path(wv._lines_file(load, frame))
            filename.parent.mkdir(parents=True, exist_ok=True)
            filename.write_bytes(b"lines")
    monkeypatch.setattr(wave_module, "wavecal", run)
    assert wv.build_wave([123, 124], psfid=50, nofit=True) is None
    assert all(Path(wv._lines_file(load, frame)).is_file()
               for frame in (123, 124))


def test_build_wave_nofit_does_not_delete_wave_product(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    write_products(load, 123)

    def run(frames, **kwargs):
        path = Path(wv._lines_file(load, 123))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"lines")

    monkeypatch.setattr(wave_module, "wavecal", run)
    wv.build_wave(123, psfid=50, nofit=True)
    assert not load.delete_calls
    assert load.product_exists("wave", 123)


def test_build_wave_existing(monkeypatch, tmp_path, capsys):
    load, locks, process_calls = patch_common(monkeypatch, tmp_path)
    write_products(load, 123)
    assert wv.build_wave(123, verbose=True) is None
    assert not process_calls
    assert not locks
    assert "wave product 123 already exists" in capsys.readouterr().out


def test_build_wave_requires_psf(monkeypatch, tmp_path):
    patch_common(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="psfid or modelpsf"):
        wv.build_wave(123)


def test_build_wave_requires_good_arc(monkeypatch, tmp_path):
    patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(wv, "_check_arc", lambda *args: (False, "bad"))
    with pytest.raises(ValueError, match="No input arc"):
        wv.build_wave(123, psfid=50)


def test_build_wave_clears_lock_on_failure(monkeypatch, tmp_path):
    _, locks, _ = patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(wave_module, "wavecal", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="all chip"):
        wv.build_wave(123, psfid=50)
    assert locks[-1][1] == {"clear": True}


def test_build_multiwave_uses_available_lines_without_requiring_all(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    line = Path(wv._lines_file(load, 123)); line.parent.mkdir(parents=True); line.write_bytes(b"x")
    calls = []
    def run(frames, **kwargs):
        calls.append((frames, kwargs))
        write_products(load, 60000, "multiwave")
    monkeypatch.setattr(wave_module, "wavecal", run)
    wv.build_multiwave([123, 124, 125], name=60000)
    assert calls[0][0] == [123, 124, 125]
    assert calls[0][1]["dependencies"] is False


def test_build_multiwave_requires_some_lines(monkeypatch, tmp_path):
    patch_common(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="No individual"):
        wv.build_multiwave([123, 124], name=60000)


def test_build_multiwave_existing_short_circuits(monkeypatch, tmp_path,
                                                  capsys):
    load, locks, _ = patch_common(monkeypatch, tmp_path)
    write_products(load, 60000, "multiwave")
    assert wv.build_multiwave(
        [123, 124], name=60000, verbose=True) is None
    assert not locks
    assert "multiwave product 60000 already exists" in capsys.readouterr().out


def test_build_multiwave_explicit_dependencies(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    singles = []
    def single(frames, **kwargs):
        singles.append(frames)
        for frame in frames:
            path = Path(wv._lines_file(load, frame))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    monkeypatch.setattr(wv, "build_wave", single)
    monkeypatch.setattr(wave_module, "wavecal",
                        lambda frames, **kwargs: write_products(
                            load, 60000, "multiwave"))
    wv.build_multiwave([1, 2, 3, 4], name=60000, dependencies=True,
                       single_builder_options={"psfid": 50})
    assert singles == [[1, 2], [3, 4]]


def test_build_dailywave_forwards_dependency_policy(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    calls = []
    def run(mjd, **kwargs):
        calls.append((mjd, kwargs))
        write_products(load, mjd, "dailywave")
    monkeypatch.setattr(wave_module, "dailywave", run)
    wv.build_dailywave(60000, dependencies=False)
    assert calls[0][1]["dependencies"] is False
    assert calls[0][1]["observatory"] == "apo"


def test_build_dailywave_dependencies_can_be_enabled(monkeypatch, tmp_path):
    load, _, _ = patch_common(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(wave_module, "dailywave",
                        lambda mjd, **kwargs: (
                            calls.append(kwargs),
                            write_products(load, mjd, "dailywave")))
    wv.build_dailywave(60000, dependencies=True)
    assert calls[0]["dependencies"] is True


def test_build_dailywave_existing_short_circuits(monkeypatch, tmp_path,
                                                  capsys):
    load, locks, _ = patch_common(monkeypatch, tmp_path)
    write_products(load, 60000, "dailywave")
    assert wv.build_dailywave(60000, verbose=True) is None
    assert not locks
    assert "dailywave product 60000 already exists" in capsys.readouterr().out


def test_build_dailywave_clears_lock_on_failure(monkeypatch, tmp_path):
    _, locks, _ = patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(wave_module, "dailywave", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="all chip"):
        wv.build_dailywave(60000)
    assert locks[-1][1] == {"clear": True}


def test_build_dailywave_rejects_nofit(monkeypatch, tmp_path):
    patch_common(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="individual"):
        wv.build_dailywave(60000, nofit=True)


def test_makecal_uses_current_wave_builder(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("apogee_drp.apred.cal.wavecal.build_wave",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={})
    monkeypatch.setattr(context, "row", lambda *args, **kwargs: None)
    monkeypatch.setattr(context, "calibrations", lambda mjd: {"modelpsf": "40-50"})
    makecal.wave("123", context)
    assert calls[0][0] == ([123],)
    assert calls[0][1]["modelpsf"] == "40-50"


def test_makecal_multiwave_never_builds_dependencies(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "apogee_drp.apred.cal.wavecal.build_multiwave",
        lambda *args, **kwargs: calls.append((args, kwargs)))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={},
        dependencies=True)
    monkeypatch.setattr(
        context, "frames", lambda *args, **kwargs: [123, 124])
    monkeypatch.setattr(context.load, "product_exists",
                        lambda product, name: True)
    makecal.multiwave("60000", context)
    assert calls[0][0] == ([123, 124],)
    assert calls[0][1]["dependencies"] is False


def test_makecal_multiwave_measures_unmeasured_pairs(monkeypatch, tmp_path):
    """As mkmultiwave.pro: MAKECAL,wave=pair,/nofit for each exposure pair
    without apLines, with that night's PSF, before the combined fit."""
    from apogee_drp.apred.cal import wavecal as wavecal_module
    measured, fitted = [], []
    monkeypatch.setattr("apogee_drp.apred.cal.wavecal.build_wave",
                        lambda pair, **kwargs: measured.append((list(pair), kwargs)))
    monkeypatch.setattr("apogee_drp.apred.cal.wavecal.build_multiwave",
                        lambda *args, **kwargs: fitted.append(args))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={})
    monkeypatch.setattr(context, "frames",
                        lambda *args, **kwargs: [11, 12, 21, 22])
    monkeypatch.setattr(context, "mjd", lambda frame: 60000 + frame // 10)
    monkeypatch.setattr(context, "calibrations", lambda mjd: {
        "darkid": 1, "flatid": 2, "fiberid": 3, "psfid": mjd})
    monkeypatch.setattr(makecal, "_selected_psf",
                        lambda ctx, cal, number: (cal["psfid"], None))
    # The first pair is already measured.
    for frame in (11, 12):
        path = Path(wavecal_module._lines_file(context.load, frame))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    makecal.multiwave("60000", context)
    assert [pair for pair, _ in measured] == [[21, 22]]
    assert measured[0][1]["nofit"] is True
    assert measured[0][1]["psfid"] == 60002
    assert fitted == [([11, 12, 21, 22],)]


@pytest.mark.parametrize("dependencies", [False, True])
def test_makecal_dailywave_forwards_dependency_policy(
        monkeypatch, tmp_path, dependencies):
    calls = []
    monkeypatch.setattr(
        "apogee_drp.apred.cal.wavecal.build_dailywave",
        lambda *args, **kwargs: calls.append((args, kwargs)))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={},
        dependencies=dependencies, modelpsf="40-50")
    monkeypatch.setattr(context, "calibrations", lambda mjd: {
        "darkid": 1, "flatid": 2, "fiberid": 3})
    makecal.dailywave("60000", context)
    assert calls[0][0] == (60000,)
    assert calls[0][1]["dependencies"] is dependencies
    # It reads the nightly extractions, so no PSF or other IDs are passed
    assert not {"modelpsf", "psfid", "darkid"} & set(calls[0][1])
