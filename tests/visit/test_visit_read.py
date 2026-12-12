from unittest.mock import MagicMock

import numpy as np
from astropy.table import Table

from apogee_drp.apred.visit.models import VisitFrame
from apogee_drp.apred.visit.read import read_1d, shift_from_table
from apogee_drp.apred.visit.visit import Visit


def frame_mapping():
    return {chip: {"header": {}, "flux": np.ones((2, 4)), "err": np.ones((2, 4)),
                   "mask": np.zeros((2, 4), dtype=np.int16)} for chip in "abc"}


def make_visit(**kwargs):
    load = MagicMock()
    load.filename.side_effect = lambda kind, chip=None, **kw: (
        {c: f"/tmp/ap{kind}-{c}-{kw.get('num', 0)}.fits" for c in chip}
        if isinstance(chip, list) else f"/tmp/ap{kind}-{chip}.fits")
    values = dict(planfile="apPlan.yaml", plan={}, load=load, apred="daily",
                  telescope="apo25m", mjd=61377, plateid=12345, field="f",
                  platetype="normal", exposures=[{"name": 12345678}],
                  waveid=61377, lsfid=40030031)
    values.update(kwargs)
    return Visit(**values), load


def test_read_1d_uses_apload_spectrum():
    visit, load = make_visit()
    load.spectrum.return_value = frame_mapping()

    frame = read_1d(visit, "12345678")

    assert isinstance(frame, VisitFrame)
    load.spectrum.assert_called_once_with(12345678)
    assert frame.chipb.filename == "/tmp/ap1D-b-12345678.fits"


def test_visit_chip_files_use_apload_multiple_chip_interface():
    visit, load = make_visit()

    files = visit.cframe_files("12345678")

    load.filename.assert_called_once_with(
        "Cframe", chip=["a", "b", "c"], num=12345678, plate=12345, mjd=61377, field="f")
    assert files == [f"/tmp/apCframe-{c}-12345678.fits" for c in "abc"]


def test_visit_frame_number_and_plate_types():
    visit, _ = make_visit(platetype="single")
    assert Visit.frame_number({"name": 1234}) == "00001234"
    assert Visit.frame_number(5678) == "00005678"
    assert visit.single and visit.full_reduction
    assert not make_visit(platetype="cal")[0].full_reduction


def test_shift_from_table_restores_chipshift_orientation():
    table = Table({"TYPE": ["xcorr"], "SHIFTFIT": [[0.5, 0.0]], "SHIFTERR": [0.01],
                   "CHIPSHIFT": [np.arange(6.0).reshape(2, 3)], "CHIPFIT": [np.zeros(4)]})
    shift = shift_from_table(table)
    assert shift["type"] == "xcorr"
    assert shift["chipshift"].shape == (3, 2)
    np.testing.assert_array_equal(shift["chipshift"], np.arange(6.0).reshape(2, 3).T)
    assert shift_from_table(None) == {}
