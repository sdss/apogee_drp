from unittest.mock import MagicMock

import numpy as np
from astropy.table import Table

from apogee_drp import datamodel as dm
from apogee_drp.datamodel.frame import ChipFrame, Frame
from apogee_drp.apred.visit.read import read_1d, shift_from_table
from apogee_drp.apred.visit.visit import Visit


def make_1d_files(directory, num):
    """Write three small ap1D files, with WAVEPARS, and return their names."""
    files = [str(directory / f"ap1D-{chip}-{num}.fits") for chip in "abc"]
    chips = [ChipFrame(np.ones((2, 4), np.float32), np.ones((2, 4), np.float32),
                       np.zeros((2, 4), np.int16),
                       wcoef=np.arange(28.0).reshape(2, 14)) for _ in "abc"]
    dm.write_files(Frame(*chips), "1D", files)
    return files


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


def test_read_1d_reads_the_ap1d_layout(tmp_path):
    visit, load = make_visit()
    files = make_1d_files(tmp_path, 12345678)
    load.filename.side_effect = lambda kind, chip=None, **kw: {
        c: f for c, f in zip("abc", files)}

    frame = read_1d(visit, "12345678")

    assert isinstance(frame, Frame)
    assert frame.chipb.filename == files[1]
    assert frame.chipb.flux.shape == (2, 4)
    # WAVEPARS is (14, nfiber) on disk, (nfiber, 14) in memory.
    np.testing.assert_array_equal(frame.chipc.wcoef, np.arange(28.0).reshape(2, 14))
    assert frame.chipa.sky is None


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
