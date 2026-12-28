"""Synthetic-ramp tests of the gain, IPC and ramp-linearity estimators (apred/cal/gain.py)."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from apogee_drp.apred.cal import gain

RNG = np.random.default_rng(1234)


def flat_ramp(g, nread, rate_e, rn=4.0, ipc_alpha=0.0, rng=RNG):
    """Ramp in ADU of a flat with Poisson electrons, gain g (e-/ADU), white read noise rn (ADU)
    and optional nearest-neighbour IPC (fraction alpha to each of 4 neighbours)."""
    shape = (2048, 2048)
    q = np.zeros(shape)
    cube = np.empty((nread,) + shape, np.float32)
    for k in range(nread):
        if k:
            q += rng.poisson(rate_e, shape)
        s = q
        if ipc_alpha:
            s = (1 - 4 * ipc_alpha) * q + ipc_alpha * (np.roll(q, 1, 0) + np.roll(q, -1, 0)
                                                     + np.roll(q, 1, 1) + np.roll(q, -1, 1))
        cube[k] = s / g + rng.normal(0, rn, shape)
    return cube


def dark_ramp(nread, rn=4.0, rng=RNG):
    return rng.normal(0, rn, (nread, 2048, 2048)).astype(np.float32)


@pytest.fixture(scope="module")
def ipc_ramps():
    g, alpha = 1.8, 0.013
    rate = RNG.uniform(800, 1200, (2048, 2048))      # electrons per read, varies by pixel
    flats = [flat_ramp(g, 9, rate, ipc_alpha=alpha) for _ in range(2)]
    darks = [dark_ramp(9) for _ in range(2)]
    return g, alpha, flats, darks


def test_gain_and_ipc_recovered(ipc_ramps):
    g, alpha, flats, darks = ipc_ramps
    good = np.ones((2048, 2048), bool)
    rows, drows = [], []
    for i, c in enumerate(flats):
        rows += gain.second_difference_sums(c, good, flat=True, kmin=1, mmax=3, label=i)
    for c in darks:
        drows += gain.second_difference_sums(c, good, flat=False, kmin=1, mmax=3)
    v = (1 - 4 * alpha) ** 2 + 4 * alpha ** 2         # per-pixel variance fraction
    for amp in (0, 3):
        r = gain.fit_gain(*gain.amp_points(rows, drows, amp))
        # pixels on the frame edge see the np.roll wrap; amp boundaries drop pairs: allow 1.5%
        assert r["g_conv"] == pytest.approx(g, rel=0.015)
        assert r["g_var"] == pytest.approx(g / v, rel=0.015)
        assert r["ipc"] == pytest.approx(1 / v - 1, abs=0.01)


def test_linearity_correction_removes_bias():
    """A response S = Q(1 + bQ) makes the apparent gain high; the corrected fit recovers g."""
    g, b = 2.5, -3e-6
    rate = RNG.uniform(1500, 2500, (2048, 2048))
    good = np.ones((2048, 2048), bool)

    def nonlin(c):
        c = c.copy()
        s = c - c[0]
        return c[0] + s * (1 + b * s)

    rows, drows = [], []
    for i in range(2):
        rows += gain.second_difference_sums(nonlin(flat_ramp(g, 9, rate)), good, kmin=1, mmax=3, label=i)
        drows += gain.second_difference_sums(dark_ramp(9), good, flat=False, kmin=1, mmax=3)
    pts = gain.amp_points(rows, drows, 1)
    raw = gain.fit_gain(*pts)["g_conv"]
    cor = gain.fit_gain(*pts, linearity=(b, 0.0))["g_conv"]
    assert raw > g * 1.01
    assert cor == pytest.approx(g, rel=0.01)


def test_amp_points_level_cut(ipc_ramps):
    _, _, flats, darks = ipc_ramps
    good = np.ones((2048, 2048), bool)
    rows = gain.second_difference_sums(flats[0], good, kmin=1, mmax=2)
    drows = gain.second_difference_sums(darks[0], good, flat=False, kmin=1, mmax=2)
    X_all = gain.amp_points(rows, drows, 0)[0]
    X_cut = gain.amp_points(rows, drows, 0, qmax=2000)[0]
    assert 0 < len(X_cut) < len(X_all)


def test_ramp_linearity_separates_lamp_drift():
    b_true = [-2e-6, -3e-6, -4e-6, -5e-6]
    nread, shape = 12, (2048, 2048)
    yy, xx = np.mgrid[0:2048, 0:2048]
    rows = []
    for f in range(2):
        rate = 600 + 900 * (yy / 2048) + 200 * np.sin(xx / 300.0)     # spread of tile rates
        lamp = 1 + 0.01 * np.arange(nread) / nread * (1 + f)           # lamp brightens in the ramp
        q = np.cumsum(lamp[:, None, None] * rate[None], axis=0)      # read 0 one interval after reset
        bmap = np.repeat(np.array(b_true), 512)[None, :]
        cube = (q * (1 + bmap * q)).astype(np.float32)
        rows.append(gain.linearity_rows(cube, np.ones(shape, bool), frame=f))
    out = gain.fit_ramp_linearity(np.concatenate(rows))
    for a in range(4):
        assert out[a]["b"] == pytest.approx(b_true[a], rel=0.1)


def load_mkgaintable():
    path = Path(__file__).resolve().parents[2] / "bin" / "mkgaintable"
    loader = importlib.machinery.SourceFileLoader("mkgaintable", str(path))
    spec = importlib.util.spec_from_loader("mkgaintable", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def test_mkgaintable_combine(tmp_path):
    mk = load_mkgaintable()
    cfg = {"kmin": 10, "sites": {"apo": {"telescope": "apo25m", "epochs": [
        {"mjd": [55600, 99999], "note": "test", "systematic": 0.01,
         "nights": [{"mjd": 60000, "flats": [1], "darks": [2]}, {"mjd": 60001, "flats": [3], "darks": [4]}]}]}}}
    for mjd, g in ((60000, 1.80), (60001, 1.82)):
        chips = {c: {"amps": [{"g_conv": g + 0.01 * a, "g_var": 2.0, "ipc": 0.11, "icpt_conv": 0, "n": 10}
                              for a in range(4)], "per_flat": {}, "nread": 30, "kmin": 10} for c in "abc"}
        json.dump({"site": "apo", "mjd": mjd, "night": {}, "chips": chips},
                  open(mk.night_file(str(tmp_path), "apo", mjd), "w"))
    out = tmp_path / "detector_gain.yml"
    mk.do_combine(cfg, str(tmp_path), str(out), "inputs.yml")
    from apogee_drp.apred.cal.detector import load_measured_gain
    mg = load_measured_gain("apo", "b", 60500, path=out)
    np.testing.assert_allclose(mg["gain"], [1.81, 1.82, 1.83, 1.84], atol=1e-3)
    np.testing.assert_allclose(mg["ipc"], 0.11, atol=1e-3)
    assert mg["spread"][0] == pytest.approx(0.01 / 1.81, abs=1e-3)


def test_inputs_file_matches_table_epochs():
    """The inputs file and the committed table list the same epochs and nights."""
    import yaml
    root = Path(__file__).resolve().parents[2] / "data" / "cal"
    cfg = yaml.safe_load(open(root / "detector_gain_inputs.yml"))
    tab = yaml.safe_load(open(root / "detector_gain.yml"))
    for site in ("apo", "lco"):
        assert [e["mjd"] for e in cfg["sites"][site]["epochs"]] == [e["mjd"] for e in tab["sites"][site]]
        for e, t in zip(cfg["sites"][site]["epochs"], tab["sites"][site]):
            assert [n["mjd"] for n in e["nights"]] == [int(m) for m in t["nights"]]
