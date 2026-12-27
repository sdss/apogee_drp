"""Unit tests for the persistence trap model (apred/cal/persisttrap.py).

Small synthetic cases with known answers:

1. darks and idle gaps only drain, by exp(-t/tau) (slowed by idle_rate);
2. a lit exposure fills traps toward g(S), faster with a shorter capture
   time, and one flat fills fewer traps than three when capture is slow;
3. read_model's per-read charge equals the drain of the state over the
   same reads (charge is conserved), and is zero at read 1.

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
    # Charge given up between read 1 and read 30 = drop in A over 29 reads.
    after = emission_amplitudes(read_dark(st, m, 29, 10.6), m)
    np.testing.assert_allclose(P[-1], (A - after).sum(axis=0), rtol=1e-5)


def test_model_shape_check():
    with pytest.raises(ValueError):
        TrapModel(taus=[1.0, 2.0], pops=[(1, 1, 1)], N=np.zeros((1, 3, 4)),
                  yy=np.arange(4), xx=np.arange(4))
