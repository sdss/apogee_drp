"""Tests for apogee_drp.apred.cal.refcoupling (coupling and read noise from darks)."""

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import ap3d
from apogee_drp.apred.cal import refcoupling as rc

from .test_refcorr_fitted import _joint_ramp


@pytest.fixture(scope="module")
def ramp():
    return _joint_ramp(nread=7, a_hp=0.8, a_row=0.5)


def test_sums_and_solve_recover_synthetic_coupling(ramp):
    sums = rc.coupling_sums(ramp)
    sums += rc.coupling_sums(_joint_ramp(nread=7, seed=9))
    assert sums.nramp == 2
    c = rc.solve_coupling(sums)
    np.testing.assert_allclose(c["hp"], 0.8, atol=0.03)
    np.testing.assert_allclose(c["mid"], 0.0, atol=0.05)
    # the drift is in the reference output (x1) and in the side columns (x0.5):
    # only the combined prediction is constrained
    combined = c["lo_ro"] + 0.5 * (c["lo_left"] + c["lo_right"])
    np.testing.assert_allclose(combined[:, 1:], 0.5, atol=0.05)


def test_table_round_trip():
    c = {"hp": np.arange(4) * 0.1, "mid": np.full(4, 0.2), "lo_ro": np.arange(12.).reshape(4, 3) / 20,
         "lo_left": np.full((4, 3), 0.3), "lo_right": np.full((4, 3), 0.4),
         "band_edges_hz": np.array([1.0, 10.0]), "row_time_s": 0.0052, "width": 32}
    t = rc.coupling_table(c)
    assert len(t) == 4
    back = rc.table_to_coupling(t, source="x")
    for k in ("hp", "mid", "lo_ro", "lo_left", "lo_right", "band_edges_hz"):
        np.testing.assert_allclose(back[k], c[k], rtol=1e-6)
    assert back["width"] == 32 and back["source"] == "x"
    assert ap3d._is_coupling_table(back)


def test_measure_read_noise_white():
    rng = np.random.default_rng(2)
    cubes = [rng.normal(0, 5.0, (12, 2048, 2048)).astype(np.float32) for _ in range(3)]
    utr, cds, n = rc.measure_read_noise(iter(cubes), nslope=45)
    assert n == 10
    np.testing.assert_allclose(cds, 5.0, rtol=0.03)
    np.testing.assert_allclose(utr, 5.0, rtol=0.03)
    with pytest.raises(ValueError):
        rc.measure_read_noise(iter(cubes[:1]))
