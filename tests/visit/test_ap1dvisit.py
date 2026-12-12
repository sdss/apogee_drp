"""Unit tests for the ap1dvisit driver helpers."""

import numpy as np

from apogee_drp.apred.ap1dvisit import _fiber_types, _frame_score, _science_indices
from apogee_drp.apred.visit.models import ChipFrame, VisitFrame
from apogee_drp.apred.visit.read import sanitize_frame
from apogee_drp.apred.visit.summary import select_visit_objects


def _chip(flux, err):
    flux = np.asarray(flux, dtype=float)
    return ChipFrame(flux, np.asarray(err, dtype=float), np.zeros(flux.shape, dtype=np.int32))


def test_sanitize_frame_marks_bad_pixels_once():
    frame = VisitFrame(*[_chip([[1.0, np.nan, 3.0]], [[1.0, 2.0, 0.0]]) for _ in range(3)])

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
    frame = VisitFrame(*[_chip(flux, np.ones((300, 4))) for _ in range(3)])
    score = _frame_score(frame, rows, np.array([0, 1]), single=False)
    assert np.isclose(score, np.median([10.0 + 5.0, 8.0 + 2.5]))


def test_fiber_types_map_fibers_to_rows():
    plugmap = {"fiberdata": _fiber_table()}
    types = _fiber_types(plugmap, 300)
    assert types[0] == "STAR" and types[2] == "SKY" and types[105] == "STAR"
    assert types[10] == ""
