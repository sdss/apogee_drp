"""The one PSF rule of the calibration builders (makecal._selected_psf)
and the night's nearest PSF (cal.utils.nearest_night_psf)."""

from pathlib import Path

import pytest

from apogee_drp.apred import makecal as makecal_module
from apogee_drp.apred.cal.utils import nearest_night_psf


class FakeLoad:
    """Loader whose apPSF files live in one directory; ``complete`` lists
    the PSF IDs whose files all exist."""

    apred = "test"
    telescope = "apo25m"
    prefix = "ap"

    def __init__(self, directory, complete=()):
        self.directory = Path(directory)
        self.complete = {int(value) for value in complete}

    def filename(self, kind, num, chip):
        return str(self.directory / f"apPSF-{chip}-{int(num):08d}.fits")

    def product_exists(self, product, name):
        return product == "psf" and int(name) in self.complete


def night(tmp_path, ids, complete=None):
    for value in ids:
        (tmp_path / f"apPSF-b-{value:08d}.fits").touch()
    return FakeLoad(tmp_path, ids if complete is None else complete)


def context(load, **options):
    return makecal_module.CalibrationContext(
        load=load, calfile="unused.par", allcaldict={}, **options)


def test_nearest_night_psf_picks_closest_complete_psf(tmp_path):
    load = night(tmp_path, [40620003, 40620040, 40630001],
                 complete=[40620003, 40630001])
    # 40620040 is closer but incomplete; 40630001 is another night
    assert nearest_night_psf(load, 40620035) == 40620003


def test_nearest_night_psf_none_without_psf(tmp_path):
    assert nearest_night_psf(night(tmp_path, []), 40620035) is None


def test_explicit_psfid_wins(tmp_path):
    ctx = context(night(tmp_path, []), psfid=5, modelpsf="7-8")
    assert makecal_module._selected_psf(ctx, {"modelpsf": "1-2"}, 1) == (5, None)


def test_model_psf_option_then_valid_model_psf(tmp_path):
    load = night(tmp_path, [])
    assert makecal_module._selected_psf(
        context(load, modelpsf="7-8"), {"modelpsf": "1-2"}, 1) == (None, "7-8")
    assert makecal_module._selected_psf(
        context(load), {"modelpsf": "1-2"}, 1) == (None, "1-2")


def test_plate_era_uses_nights_nearest_psf(tmp_path):
    load = night(tmp_path, [24100012, 24100060])
    assert makecal_module._selected_psf(
        context(load), {}, 24100050) == (24100060, None)


def test_no_psf_at_all_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No PSF to extract exposure 24100050"):
        makecal_module._selected_psf(context(night(tmp_path, [])), {}, 24100050)


def test_librarypsf_option_is_refused():
    with pytest.raises(ValueError, match="librarypsf is no longer supported"):
        makecal_module._context_from_arguments(None, None, {
            "load": FakeLoad("."), "calfile": "unused.par",
            "allcaldict": {}, "librarypsf": True})
