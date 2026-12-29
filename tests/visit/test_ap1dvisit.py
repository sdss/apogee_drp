"""Unit tests for the ap1dvisit driver helpers."""

import numpy as np
import pytest

from apogee_drp.apred.ap1dvisit import _fiber_types, _frame_score, _science_indices
from apogee_drp.datamodel.frame import ChipFrame, Frame
from apogee_drp.apred.visit.read import sanitize_frame
from apogee_drp.apred.visit.summary import select_visit_objects


def _chip(flux, err):
    flux = np.asarray(flux, dtype=float)
    return ChipFrame(flux, np.asarray(err, dtype=float), np.zeros(flux.shape, dtype=np.int32))


def test_sanitize_frame_marks_bad_pixels_once():
    frame = Frame(*[_chip([[1.0, np.nan, 3.0]], [[1.0, 2.0, 0.0]]) for _ in range(3)])

    assert sanitize_frame(frame, bad_error=999.0) == 6
    for chip in frame:
        np.testing.assert_array_equal(chip.flux, [[1.0, 0.0, 0.0]])
        np.testing.assert_array_equal(chip.err, [[1.0, 999.0, 999.0]])
        np.testing.assert_array_equal(chip.mask, [[0, 1, 1]])


def _fiber_table():
    dtype = [
        ("fiberid", "i4"),
        ("spectrographid", "i4"),
        ("holetype", "U10"),
        ("objtype", "U10"),
        ("tmass_style", "U20"),
        ("assigned", "i4"),
        ("on_target", "i4"),
        ("valid", "i4"),
        ("mag", "f4", 5),
    ]
    rows = np.zeros(5, dtype=dtype)
    rows["fiberid"] = [300, 299, 298, 297, 195]
    rows["spectrographid"] = 2
    rows["holetype"] = "OBJECT"
    rows["objtype"] = ["STAR", "HOT_STD", "SKY", "STAR", "STAR"]
    rows["tmass_style"] = ["A", "B", "C", "2MNone", "E"]
    rows["assigned"] = [1, 1, 1, 1, 0]
    rows["on_target"] = 1
    rows["valid"] = 1
    rows["mag"][:, 1] = [10.0, 8.0, 0.0, 12.0, 9.0]
    return rows


def test_select_visit_objects_plate_and_fps_rules():
    rows = _fiber_table()
    np.testing.assert_array_equal(select_visit_objects(rows, fps=False), [0, 1, 4])
    np.testing.assert_array_equal(select_visit_objects(rows, fps=True), [0, 1])


def test_science_indices_drop_sky_bright_and_fiber_195():
    rows = _fiber_table()
    np.testing.assert_array_equal(_science_indices(rows, single=False), [0, 1, 3])
    np.testing.assert_array_equal(_science_indices(rows, single=True), [0, 1, 3, 4])


def test_frame_score_is_median_zero_point():
    rows = _fiber_table()
    flux = np.ones((300, 4))
    flux[0] = 100.0          # fiber 300, H = 10
    flux[1] = 10.0           # fiber 299, H = 8
    frame = Frame(*[_chip(flux, np.ones((300, 4))) for _ in range(3)])
    score = _frame_score(frame, rows, np.array([0, 1]), single=False)
    assert np.isclose(score, np.median([10.0 + 5.0, 8.0 + 2.5]))


def test_fiber_types_map_fibers_to_rows():
    plugmap = {"fiberdata": _fiber_table()}
    types = _fiber_types(plugmap, 300)
    assert types[0] == "STAR" and types[2] == "SKY" and types[105] == "STAR"
    assert types[10] == ""


def test_failed_exposure_is_dropped_not_fatal(monkeypatch, tmp_path):
    """A failed exposure is skipped (IDL goto,BOMB1); the visit carries on."""
    from types import SimpleNamespace
    import apogee_drp.apred.ap1dvisit as A

    exposures = ["57980023", "57980024", "57980025", "57980026"]
    visit = SimpleNamespace(
        platetype="normal", exposures=exposures, frame_number=lambda e: e,
        full_reduction=True, wave_files=[], lsf_files=[], plots_dir=str(tmp_path),
        plate_files=[str(tmp_path / "apPlate.fits")], single=False, mjd=61360,
    )
    monkeypatch.setattr(A.Visit, "from_planfile", staticmethod(lambda *a, **k: visit))
    monkeypatch.setattr(A, "load_plugmap", lambda *a, **k: None)
    monkeypatch.setattr(A, "read_relflux", lambda *a, **k: None)
    monkeypatch.setattr(A, "check_files", lambda *a, **k: None)

    def reduce_exposure(visit, framenum, *a, **k):
        if framenum == "57980025":
            raise ValueError("More than half the fits are outliers!")

    read = []

    def read_cframe(visit, framenum):
        if framenum == "57980025":
            raise FileNotFoundError("missing Cframe file(s)")
        read.append(framenum)
        return SimpleNamespace(header_value=lambda key, default=None: 0.0)

    monkeypatch.setattr(A, "reduce_exposure", reduce_exposure)
    monkeypatch.setattr(A, "read_cframe", read_cframe)
    monkeypatch.setattr(A, "_frame_score", lambda *a, **k: 1.0)
    monkeypatch.setattr(A, "_shift_record", lambda frame, j, framenum, score: (j, framenum))

    result = A.ap1dvisit("asPlan-10024202-61360.yaml", dithonly=True)
    assert result.failed_frames == 1
    assert result.processed_frames == 3
    assert read == ["57980023", "57980024", "57980026"]
    assert "outliers" in result.errors[0]


@pytest.mark.parametrize("telescope", ["apo25m", "lco25m"])
@pytest.mark.parametrize("skysub", ["nearest", "rows", "hybrid"])
def test_sky_subtraction_gets_the_telescope(monkeypatch, tmp_path, telescope, skysub):
    """Every method needs it: the FPI fiber rows differ between the sites."""
    from types import SimpleNamespace
    import apogee_drp.apred.ap1dvisit as A

    class SkyReached(Exception):
        pass

    seen = {}

    def sky_subtract(frame, plugmap, **kwargs):
        seen.update(kwargs)
        raise SkyReached

    visit = SimpleNamespace(
        cframe_files=lambda n: [str(tmp_path / "missing.fits")], oned_files=lambda n: [],
        mjd=61360, full_reduction=True, skysub=skysub, telescope=telescope, force=False)
    frame = Frame(*[_chip([[1.0]], [[1.0]]) for _ in range(3)])
    monkeypatch.setattr(A, "check_files", lambda *a, **k: None)
    monkeypatch.setattr(A, "read_1d", lambda *a, **k: frame)
    monkeypatch.setattr(A, "attach_calibration", lambda *a, **k: None)
    monkeypatch.setattr(A, "sky_subtract", sky_subtract)
    state = SimpleNamespace(nodither=False, reference_frame=None, reference_command=None)
    with pytest.raises(SkyReached):
        A.reduce_exposure(visit, "57980023", {}, state, index=0)
    assert seen["telescope"] == telescope
    assert seen["method"] == skysub
