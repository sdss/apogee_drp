"""Focused tests for standalone Response calibration building."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred.cal import fluxcal
from apogee_drp.apred import makecal
from apogee_drp.apred.cal import utils as cal_utils

CHIPS = ("a", "b", "c")


class FakeLoad:
    """Loader with the product registry calls ``build_response`` uses."""

    apred = "daily"
    telescope = "apo25m"

    def __init__(self, root, wave=None):
        self.root = Path(root)
        self._wave = wave

    def cmjd(self, number):
        return "60000"

    def product_files(self, product, name, *, mjd=None):
        kind = {"flux": "Flux", "response": "Response", "wave": "Wave"}[product]
        return [str(self.root / product / f"ap{kind}-{chip}-{int(name):08d}.fits")
                for chip in CHIPS]

    def product_status(self, product, name, *, mjd=None):
        return {filename: Path(filename).is_file() and Path(filename).stat().st_size > 0
                for filename in self.product_files(product, name)}

    def product_exists(self, product, name, *, mjd=None):
        return all(self.product_status(product, name).values())

    def product_delete(self, product, name, **kwargs):
        for filename in self.product_files(product, name):
            Path(filename).unlink(missing_ok=True)

    def wave(self, num, chip=None, *, download=False):
        return {chip: {"wavelength": self._wave} for chip in CHIPS}


def patch_response(monkeypatch, tmp_path, *, reference=None):
    """Write apFlux reference spectra and apWave files; record lock calls."""
    locks = []
    monkeypatch.setattr(cal_utils.lock, "lock",
                        lambda *args, **kwargs: locks.append((args, kwargs)))
    if reference is None:
        reference = np.linspace(0.8, 1.2, 20)
    wave = np.linspace(15000, 17000, len(reference))
    load = FakeLoad(tmp_path, wave=np.broadcast_to(wave, (4, len(wave))))
    for filename in load.product_files("flux", 12):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([
            fits.PrimaryHDU(), fits.ImageHDU(), fits.ImageHDU(),
            fits.ImageHDU(reference, name="REFERENCE SPECTRUM"),
            fits.ImageHDU(reference, name="MEDIAN REFERENCE SPECTRUM"),
        ]).writeto(filename)
    for filename in load.product_files("wave", 99):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(b"wave")
    return load, locks


def test_build_response_reads_flux_without_rebuilding(monkeypatch, tmp_path):
    load, locks = patch_response(monkeypatch, tmp_path)
    flux_before = [Path(f).read_bytes() for f in load.product_files("flux", 12)]
    assert fluxcal.build_response(12, waveid=99, temp=4000, load=load) is None
    for filename in load.product_files("response", 12):
        with fits.open(filename) as hdus:
            assert hdus[0].data.shape == (20,)
            assert hdus[0].header["BBTEMP"] == 4000
            assert hdus[0].header["WAVEID"] == "99"
            assert np.all(np.isfinite(hdus[0].data))
    assert [Path(f).read_bytes() for f in load.product_files("flux", 12)] == flux_before
    assert locks[-1][1] == {"clear": True}


def test_response_is_normalized_at_green_chip_center(monkeypatch, tmp_path):
    load, _ = patch_response(monkeypatch, tmp_path, reference=np.ones(21))
    fluxcal.build_response(12, waveid=99, temp=4000, load=load)
    assert fits.getdata(load.product_files("response", 12)[1])[10] == pytest.approx(1)


def test_existing_response_short_circuits(monkeypatch, tmp_path, capsys):
    load, locks = patch_response(monkeypatch, tmp_path)
    outputs = load.product_files("response", 12)
    for filename in outputs:
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(b"existing")
    fluxcal.build_response(12, waveid=99, temp=4000, load=load, verbose=True)
    assert "already exists" in capsys.readouterr().out
    assert not locks
    assert all(Path(f).read_bytes() == b"existing" for f in outputs)


def test_partial_response_is_rebuilt(monkeypatch, tmp_path):
    load, _ = patch_response(monkeypatch, tmp_path)
    outputs = load.product_files("response", 12)
    Path(outputs[0]).parent.mkdir(parents=True)
    Path(outputs[0]).write_bytes(b"partial")
    fluxcal.build_response(12, waveid=99, temp=4000, load=load)
    assert all(Path(filename).stat().st_size > 0 for filename in outputs)
    assert Path(outputs[0]).read_bytes() != b"partial"


def test_missing_flux_is_an_explicit_dependency_error(monkeypatch, tmp_path):
    monkeypatch.setattr(cal_utils.lock, "lock", lambda *args, **kwargs: None)
    load = FakeLoad(tmp_path, wave=np.linspace(15000, 17000, 20))
    with pytest.raises(FileNotFoundError, match="Missing Response dependency"):
        fluxcal.build_response(12, waveid=99, temp=4000, load=load)


def test_nonfinite_response_is_rejected_and_lock_cleared(monkeypatch, tmp_path):
    reference = np.ones(20)
    reference[4] = 0
    load, locks = patch_response(monkeypatch, tmp_path, reference=reference)
    with pytest.raises(ValueError, match="nonfinite"):
        fluxcal.build_response(12, waveid=99, temp=4000, load=load)
    assert locks[-1][1] == {"clear": True}


def test_makecal_response_calls_only_response_builder(monkeypatch, tmp_path):
    response_calls, flux_calls = [], []
    monkeypatch.setattr(
        "apogee_drp.apred.cal.fluxcal.build_response",
        lambda *args, **kwargs: response_calls.append((args, kwargs)))
    monkeypatch.setattr(
        "apogee_drp.apred.cal.fluxcal.build_flux",
        lambda *args, **kwargs: flux_calls.append((args, kwargs)))
    monkeypatch.setattr(
        makecal.CalibrationContext, "row",
        lambda self, *args, **kwargs: {"temp": 4000, "psf": 34})
    monkeypatch.setattr(
        makecal.CalibrationContext, "calibrations",
        lambda self, mjd: {"waveid": 99})
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={},
        clobber=True, unlock=True, verbose=True)
    makecal.response("12", context)
    assert not flux_calls
    assert response_calls == [((12,), {
        "waveid": 99, "temp": 4000, "apred": context.apred,
        "telescope": context.telescope, "clobber": True, "unlock": True,
        "verbose": True})]
