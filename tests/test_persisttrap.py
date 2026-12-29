"""Unit tests for the persistence trap model (apred/cal/persisttrap.py).

Small synthetic cases with known answers:

1. darks and idle gaps only drain, by exp(-t/tau) (slowed by idle_rate);
2. a lit exposure fills traps toward g(S), faster with a shorter capture
   time, and one flat fills fewer traps than three when capture is slow;
3. read_model's per-read charge equals the drain of the state over the
   same reads (charge is conserved; read 1 is one read time after the
   start), and is zero at read 1.

Run with ``pytest -q tests/test_persisttrap.py``.
"""

import numpy as np
import pytest

from apogee_drp.apred.cal.persisttrap import (TrapModel, TrapState, idle,
                                             read_dark, read_lit,
                                             emission_amplitudes, read_model)


def _model(tau_c=1.0, idle_rate=1.0, npix=3):
    taus = np.array([100.0, 1000.0, 10000.0])
    N = np.full((1, 3, npix), 30.0)
    return TrapModel(taus=taus, pops=[(500.0, 2.0, tau_c)], N=N,
                     yy=np.arange(npix), xx=np.arange(npix), idle_rate=idle_rate)


def _filled(model):
    st = TrapState.empty(model, 0.0)
    return read_lit(st, model, rate=np.full(model.npix, 4000.0), nread=10,
                    readtime=10.6)


# 1. Draining ---------------------------------------------------------------
def test_dark_drains_exponentially():
    m = _model()
    st = _filled(m)
    out = read_dark(st, m, nread=60, readtime=10.6)
    expect = st.f * np.exp(-60 * 10.6 / m.taus)[None, :, None]
    np.testing.assert_allclose(out.f, expect, rtol=1e-5)
    assert out.t == pytest.approx(st.t + 60 * 10.6)


@pytest.mark.parametrize("rate", [1.0, 0.1, 0.0])
def test_idle_rate_slows_draining(rate):
    m = _model(idle_rate=rate)
    st = _filled(m)
    out = idle(st, m, 1800.0)
    expect = st.f * np.exp(-rate * 1800.0 / m.taus)[None, :, None]
    np.testing.assert_allclose(out.f, expect, rtol=1e-5)
    assert np.all(idle(st, m, -5.0).f == st.f)  # negative gaps count as zero


# 2. Filling ------------------------------------------------------------------
def test_dark_pixels_stay_empty_and_fill_is_bounded():
    m = _model()
    st = read_lit(TrapState.empty(m, 0.0), m, rate=np.array([0.0, 50.0, 1e5]),
                  nread=10, readtime=10.6)
    assert np.all(st.f[..., 0] == 0)
    assert np.all((st.f >= 0) & (st.f <= 1))
    assert np.all(st.f[..., 2] > st.f[..., 1])


def test_slow_capture_one_flat_fills_less_than_three():
    """With slow capture a lone flat fills well below what three do; with
    instant capture the first flat already does nearly all of it."""
    def ratio(tau_c):
        m = _model(tau_c=tau_c)
        rate = np.full(m.npix, 4000.0)
        one = read_lit(TrapState.empty(m, 0.0), m, rate, 10, 10.6)
        st = one
        for _ in range(2):
            st = read_lit(idle(st, m, 30.0), m, rate, 10, 10.6)
        a1 = emission_amplitudes(one, m).sum()
        a3 = emission_amplitudes(st, m).sum()
        return a1 / a3
    assert ratio(300.0) < 0.6
    assert ratio(1.0) > 0.85


# 3. Predicting -------------------------------------------------------------
def test_read_model_conserves_charge():
    m = _model()
    st = _filled(m)
    A = emission_amplitudes(st, m)
    P = read_model(A, m, nread=30, readtime=10.6)
    assert P.shape == (30, m.npix)
    assert np.all(P[0] == 0)
    assert np.all(np.diff(P, axis=0) >= 0)
    # Charge given up between read 1 (one read time in) and read 30.
    first = emission_amplitudes(read_dark(st, m, 1, 10.6), m)
    after = emission_amplitudes(read_dark(st, m, 30, 10.6), m)
    np.testing.assert_allclose(P[-1], (first - after).sum(axis=0), rtol=1e-5)


def test_model_shape_check():
    with pytest.raises(ValueError):
        TrapModel(taus=[1.0, 2.0], pops=[(1, 1, 1)], N=np.zeros((1, 3, 4)),
                  yy=np.arange(4), xx=np.arange(4))


# 4. Files ------------------------------------------------------------------
def test_file_round_trips(tmp_path):
    """apPersistModel, apHist and apTrapState write and read back; the
    compressed images keep the quantization step they were written with."""
    from astropy.table import Table
    from apogee_drp import datamodel as dm

    rng = np.random.default_rng(0)
    pm = dm.PersistModel(taus=np.array([30.0, 300.0]),
                         pops=Table(dict(S0=[165.0], POW=[2.0], TAU_C=[300.0])),
                         pixels=Table(dict(Y=np.arange(5, dtype=np.int16),
                                           X=np.arange(5, dtype=np.int16))),
                         N=rng.uniform(0, 40, (1, 2, 5)).astype(np.float32))
    pm.header["IDLERATE"] = 0.1
    f = str(tmp_path / "apPersistModel-c-56000.fits")
    dm.write_files(pm, "PersistModel", f)
    back = dm.read_files("PersistModel", f)
    np.testing.assert_array_equal(back.N, pm.N)
    assert back.header["IDLERATE"] == 0.1 and list(back.pops["tau_c"]) == [300.0]

    rate = rng.uniform(0, 3000, (64, 64)).astype(np.float32)
    hist = dm.PersistHist(exposures=Table(dict(NUM=[1, 2], IMAGETYP=["QUARTZFLAT", "DARK"],
                                               TSTART=[0.0, 200.0], NREAD=[10, 60],
                                               READTIME=[10.6, 10.6], LIT=[True, False])),
                          rates=[rate])
    f = str(tmp_path / "apHist-c-56000.fits")
    dm.write_files(hist, "Hist", f)
    back = dm.read_files("Hist", f)
    assert len(back.rates) == 1 and list(back.exposures["num"]) == [1, 2]
    assert np.abs(back.rates[0] - rate).max() <= 0.1

    amp = rng.uniform(0, 50, (7, 1000)).astype(np.float32)
    ts = dm.TrapState(amplitudes=amp)
    ts.header["NUM"] = 2
    f = str(tmp_path / "apTrapState-c-00000002.fits")
    dm.write_files(ts, "TrapState", f)
    back = dm.read_files("TrapState", f)
    assert back.header["NUM"] == 2
    assert np.abs(back.amplitudes - amp).max() <= 0.01


def test_model_file_conversion(tmp_path):
    from apogee_drp import datamodel as dm
    from apogee_drp.apred.cal.persisttrap import model_from_file, model_to_file
    m = _model(tau_c=300.0, idle_rate=0.1)
    f = str(tmp_path / "apPersistModel-b-60000.fits")
    dm.write_files(model_to_file(m), "PersistModel", f)
    back = model_from_file(dm.read_files("PersistModel", f))
    np.testing.assert_array_equal(back.N, m.N)
    assert back.pops == m.pops and back.idle_rate == 0.1
    np.testing.assert_array_equal(back.yy, m.yy)


# 5. The nightly history step ------------------------------------------------
def _night():
    from astropy.table import Table
    names = ["NUM", "IMAGETYP", "TSTART", "NREAD", "READTIME", "LIT"]
    rows = [(1, "DARK", 0.0, 60, 10.6, False), (2, "QUARTZFLAT", 700.0, 10, 10.6, True),
            (3, "DARK", 900.0, 60, 10.6, False), (4, "DOMEFLAT", 3000.0, 5, 10.6, True),
            (5, "DARK", 3100.0, 30, 10.6, False)]
    return Table(rows=rows, names=names)


def test_run_night_matches_step_by_step():
    from apogee_drp.apred.cal.history import run_night
    m = _model(tau_c=300.0, idle_rate=0.1)
    ex = _night()
    rates = [np.full((2048, 2048), 3000.0, np.float32), np.full((2048, 2048), 800.0, np.float32)]
    amps, end = run_night(ex, rates, m)
    assert len(amps) == len(ex)
    assert np.all(amps[0] == 0) and np.all(amps[1] == 0)  # nothing lit yet
    # By hand: after the quartz, the next dark starts after a 94 s idle gap.
    st = TrapState.empty(m, 0.0)
    st = read_dark(st, m, 60, 10.6)
    st = idle(st, m, 700.0 - st.t)
    st = read_lit(st, m, np.full(m.npix, 3000.0), 10, 10.6)
    st = idle(st, m, 900.0 - st.t)
    np.testing.assert_allclose(amps[2], emission_amplitudes(st, m), rtol=1e-6)
    assert end.t == pytest.approx(3100.0 + 30 * 10.6)
    # With save, the same amplitudes are handed over one at a time instead.
    got = []
    none, end2 = run_night(ex, rates, m, save=lambda row, A: got.append((row["NUM"], A)))
    assert none == [] and [n for n, _ in got] == [1, 2, 3, 4, 5]
    for (_, A), B in zip(got, amps):
        np.testing.assert_array_equal(A, B)
    np.testing.assert_array_equal(end2.f, end.f)


def test_hist_endstate_round_trip(tmp_path):
    from apogee_drp import datamodel as dm
    from apogee_drp.apred.cal.history import run_night
    m = _model(tau_c=300.0)
    ex = _night()
    rates = [np.full((2048, 2048), 3000.0, np.float32)] * 2
    amps, end = run_night(ex, rates, m)
    hist = dm.PersistHist(exposures=ex, rates=rates, endstate=end.f)
    hist.header["ENDTIME"] = end.t
    f = str(tmp_path / "apHist-b-60000.fits")
    dm.write_files(hist, "Hist", f)
    back = dm.read_files("Hist", f)
    np.testing.assert_array_equal(back.endstate, end.f)
    assert len(back.rates) == 2
    only = dm.read_files("Hist", f, fields=("endstate",))
    np.testing.assert_array_equal(only.endstate, end.f)


# 6. ap3d's choice of files ---------------------------------------------------
def test_ap3d_trap_files(tmp_path):
    """Only chips with a trap-format apPersistModel are corrected, and a
    missing apTrapState is reported."""
    from astropy.io import fits
    from apogee_drp import datamodel as dm
    from apogee_drp.apred.ap3d import _trap_files
    from apogee_drp.apred.cal.persisttrap import model_to_file

    class Load:
        def filename(self, root, num=None, mjd=None, chip=None):
            key = num if root == "TrapState" else mjd
            return str(tmp_path / f"ap{root}-{chip}-{key}.fits")

    load = Load()
    dm.write_files(model_to_file(_model()), "PersistModel", load.filename("PersistModel", mjd=60000, chip="b"))
    fits.PrimaryHDU().writeto(load.filename("PersistModel", mjd=60000, chip="c"))  # old IDL-style
    assert _trap_files(load, None, 101, "b") == ({}, None)
    assert _trap_files(load, 60000, 101, "a") == ({}, None)   # no model file
    assert _trap_files(load, 60000, 101, "c") == ({}, None)   # not a trap model
    files, missing = _trap_files(load, 60000, 101, "b")
    assert missing == files["trap_state"]
    fits.PrimaryHDU().writeto(files["trap_state"])
    assert _trap_files(load, 60000, 101, "b")[1] is None


def test_split_runs():
    from apogee_drp.apred.cal.history import split_runs
    assert split_runs([], 4) == []
    assert split_runs([5, 3, 4, 10, 11, 20], 4) == [[3, 4, 5], [10, 11], [20]]
    runs = split_runs(list(range(0, 40, 2)), 2)   # 20 separate nights
    assert len(runs) <= 4 and sorted(sum(runs, [])) == list(range(0, 40, 2))


# 4. Persistence-free darks (apred/cal/dark.py) -------------------------------
def test_dark_ramp_has_trap_persistence_removed(monkeypatch):
    """A dark frame with trap persistence added comes out of _prepare_ramp
    as the clean frame: the same charge ap3d removes, before the read-1
    baseline."""
    from apogee_drp.apred import ap3d
    from apogee_drp.apred.cal import dark
    from apogee_drp.apred.cal.persisttrap import READTIME
    nread, n = 8, 4
    m = TrapModel(taus=np.array([100.0, 1000.0, 10000.0]), pops=[(500.0, 2.0, 1.0)],
                  N=np.full((1, 3, 3), 30.0), yy=np.array([0, 1, 3]),
                  xx=np.array([2, 0, 3]), idle_rate=1.0)
    A = emission_amplitudes(_filled(m), m)
    rng = np.random.default_rng(1)
    clean = np.cumsum(rng.normal(2.0, 0.5, (nread, n, n)), axis=0).astype(np.float32)
    dirty = clean.copy()
    dirty[:, m.yy, m.xx] += read_model(A, m, nread, READTIME)
    monkeypatch.setattr(ap3d, "load_raw_ramp", lambda f, **k: (dirty.copy(), {}))
    monkeypatch.setattr(ap3d, "reference_correct",
                        lambda cube, header, **k: (cube, None, None, None))
    monkeypatch.setattr(ap3d, "read_persistence_trap", lambda **files: (m, A))
    trap = {"trap_state": "s", "persist_model": "p"}

    def baseline(r):
        r = r.copy(); r[1:] -= r[1]; return r
    out_on = dark._prepare_ramp("f", 1, None, ".", False, False, trap)[0]
    out_off = dark._prepare_ramp("f", 1, None, ".", False, False, None)[0]
    np.testing.assert_allclose(out_on, baseline(clean), atol=1e-4)
    np.testing.assert_allclose(out_off, baseline(dirty), atol=1e-4)
    assert np.abs(out_off - out_on)[-1, m.yy, m.xx].min() > 1.0


def test_dark_trap_inputs_need_every_trap_state(monkeypatch):
    from apogee_drp.apred import ap3d
    from apogee_drp.apred.cal import dark

    class Load:
        def cmjd(self, num):
            return 59548
    have = {1}
    monkeypatch.setattr(ap3d, "_trap_files", lambda load, pm, num, chip, mjd=None: (
        {"trap_state": f"s{num}", "persist_model": "p"}, None if num in have else f"s{num}"))
    assert dark._trap_inputs(Load(), [1], "b", None) is None
    assert dark._trap_inputs(Load(), [1], "b", 60840) == [{"trap_state": "s1", "persist_model": "p"}]
    with pytest.raises(FileNotFoundError, match="makehist on \\[59548\\]"):
        dark._trap_inputs(Load(), [1, 2], "b", 60840)
    monkeypatch.setattr(ap3d, "_trap_files", lambda *a, **k: ({}, None))
    assert dark._trap_inputs(Load(), [1, 2], "b", 60840) is None  # no model for this chip


# 5. The history seed crosses nights with no data (apred/cal/history.py) --------
def test_history_seed_skips_nights_without_apHist(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from apogee_drp.apred.cal import history
    m = _model()

    class Load:
        def filename(self, kind, mjd, chip):
            return str(tmp_path / f"apHist-{chip}-{mjd}.fits")
    (tmp_path / "apHist-b-59541.fits").write_text("x")
    f = np.full(m.N.shape, 0.25, np.float32)
    monkeypatch.setattr(history.dm, "read_files", lambda kind, path, fields=None: SimpleNamespace(
        endstate=f, header={"ENDTIME": 123.0}))
    st = history._previous_end_state(Load(), 59548, "b", m)
    assert st is not None and st.t == 123.0 and np.all(st.f == f)
    assert history._previous_end_state(Load(), 59548, "b", m, maxgap=6) is None
    assert history._previous_end_state(Load(), 59541, "b", m) is None


def test_hist_with_no_lit_exposures_round_trips(tmp_path):
    """A night of darks only: apHist has no RATE HDUs, and its end state
    still reads back (it seeds the next night)."""
    from astropy.table import Table
    from apogee_drp import datamodel as dm
    ex = Table(rows=[[1, "DARK", 0.0, 60, 10.6, False]],
               names=["NUM", "IMAGETYP", "TSTART", "NREAD", "READTIME", "LIT"])
    hist = dm.PersistHist(exposures=ex, rates=[])
    hist.endstate = np.full((1, 3, 4), 0.5, np.float32)
    hist.header["ENDTIME"] = 99.0
    f = str(tmp_path / "apHist-b-59541.fits")
    dm.write_files(hist, "Hist", f)
    back = dm.read_files("Hist", f, fields=("endstate",))
    np.testing.assert_array_equal(back.endstate, hist.endstate)
    assert float(back.header["ENDTIME"]) == 99.0
    assert len(dm.read_files("Hist", f).rates or []) == 0


# 7. The rate of a lit exposure ------------------------------------------------
def _write_apz(path, reads):
    """Write reads (nread, ny, nx) in the .apz layout of utils/apzip.py."""
    from astropy.io import fits
    reads = np.asarray(reads, np.int32)
    nread = len(reads)
    average = np.round((reads[-1] - reads[0]) / max(nread - 1, 1)).astype(np.int32)
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(average), fits.ImageHDU(reads[0])]
    hdus += [fits.ImageHDU(reads[j] - reads[j - 1] - average) for j in range(1, nread)]
    fits.HDUList(hdus).writeto(path)


def test_exposure_rate_ignores_corrupted_first_read(tmp_path):
    """The rate is (last - read 2)/(nread - 2) minus the dark's, whatever
    read 1 holds, to the 0.5 ADU rounding of the stored average."""
    from apogee_drp.apred.cal.history import exposure_rate
    rng = np.random.default_rng(3)
    true = rng.uniform(0, 500, (2048, 2560)).astype(np.float32)
    j = np.arange(12)[:, None, None]
    reads = np.round(5000 + true * j).astype(np.int32)
    reads[0] -= 250  # corrupted
    f = str(tmp_path / "apR-b-00000001.apz")
    _write_apz(f, reads)
    expect = (reads[-1] - reads[1])[:, :2048] / 10.0
    assert np.abs(exposure_rate(f) - expect).max() < 0.6
    # A dark with a constant rate, shorter than the exposure.
    dark = 2.0 * np.arange(8)[:, None, None] * np.ones((1, 2048, 2048), np.float32)
    dark[0] = -99.0  # its own read 1 is not used either
    assert np.abs(exposure_rate(f, dark) - (expect - 2.0)).max() < 0.6


def test_exposure_rate_needs_three_reads(tmp_path):
    from apogee_drp.apred.cal.history import exposure_rate
    f = str(tmp_path / "apR-b-00000002.apz")
    _write_apz(f, np.full((2, 2048, 2560), 5000))
    assert np.all(exposure_rate(f) == 0)


def test_read_lit_matches_plain_loop():
    """The blocked read_lit gives the same result as the model written out
    read by read, across a block edge, with and without a fluence cap."""
    from apogee_drp.apred.cal import persisttrap as pt
    n = pt._BLOCK + 7
    rng = np.random.default_rng(4)
    m = TrapModel(taus=[30.0, 1000.0], pops=[(5895.0, 2.08, 1.0), (136.0, 2.13, 1e6)],
                  N=np.ones((2, 2, n)), yy=np.zeros(n), xx=np.zeros(n))
    st = TrapState(rng.uniform(0, 0.5, (2, 2, n)).astype(np.float32), 0.0)
    rate = 10 ** rng.uniform(-1, 4.5, n)
    rate[:50] = -5.0
    rate[50:60] = np.nan
    for cap in (None, np.full(n, 3e4)):
        f, S = st.f.astype(np.float64), np.zeros(n)
        for _ in range(20):
            S = S + np.maximum(np.nan_to_num(rate), 0)
            if cap is not None:
                S = np.minimum(S, cap)
            for p, (S0, pw, tau_c) in enumerate(m.pops):
                g = 1 - np.exp(-(S / S0) ** pw)
                f[p] = np.where(f[p] < g, f[p] + (g - f[p]) * (1 - np.exp(-10.6 / tau_c)), f[p])
                f[p] *= np.exp(-10.6 / m.taus)[:, None]
        out = read_lit(st, m, rate, 20, 10.6, fluence_max=cap)
        np.testing.assert_allclose(out.f, f, atol=5e-6)
        assert out.t == pytest.approx(212.0)


# 8. The calibrations a night uses ----------------------------------------------
def test_night_calibrations_reads_the_master_index(monkeypatch):
    """makehist and the daily "hist" step both start with this lookup."""
    import os
    from types import SimpleNamespace
    from apogee_drp.apred.cal.history import night_calibrations
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.setenv("APOGEE_DRP_DIR", root)
    pmodel, dark = night_calibrations(SimpleNamespace(instrument="apogee-n"), 60700)
    assert pmodel == 60840 and dark > 0
    pmodel, dark = night_calibrations(SimpleNamespace(instrument="apogee-s"), 60700)
    assert pmodel is None and dark > 0
