"""Physical FPI wavelength model (apred/fpiphys.py) and its switch."""

import os
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import apogee_drp
from apogee_drp.apred import fpiphys

C = fpiphys.C
D_TRUE = 3.7363125e7
EPS = 0.225
# true per-fiber model: lambda(xt) quartic (increasing powers), chip transforms for a and c
CO_TRUE = np.array([16110.0, -640.0, -18.0, 2.5, 0.8])
P_TRUE = np.array([-1.075, 1.002, 1.082, 0.997])


def _true_wave(ichip, x):
    xi = (np.asarray(x, float) - 1023.0) / 2048.0
    xt = fpiphys._xform(P_TRUE, xi, np.full(len(xi), ichip))
    return fpiphys._design(xt) @ CO_TRUE


def _era(delta=0.0, cubic=None):
    """A flat era: no spacing correction (or a constant one), optional arc cubic."""
    ms = {'a': [4400, 4560], 'b': [4540, 4740], 'c': [4720, 4950]}
    return dict(name='T', mjdmin=0, mjdmax=99999, D0=D_TRUE, eps=EPS,
                delta={c: dict(m=ms[c], ms=[delta, delta]) for c in 'abc'},
                arccubic={c: (cubic if cubic is not None else [0.0, 0.0, 0.0, 0.0]) for c in 'abc'})


def _peaks(rows, era, noise_px=0.0, seed=1):
    """Synthetic FPI peaks and unique-line table consistent with the comb of ``era``."""
    rng = np.random.default_rng(seed)
    dense = np.linspace(0, 2047, 20001)
    rec, lines = [], []
    lid = 0
    ids = {}
    for ichip, c in enumerate('abc'):
        lam = _true_wave(ichip, dense)
        lo, hi = lam.min(), lam.max()
        mlo = int(np.ceil(2 * D_TRUE / hi - EPS)) + 1
        mhi = int(np.floor(2 * D_TRUE / lo - EPS)) - 1
        for m in range(mlo, mhi + 1):
            T = 2 * D_TRUE / (m + EPS) * (1 + fpiphys.delta_ms(era, ichip, [m])[0] / C)
            x = np.interp(T, lam[::-1], dense[::-1])
            lid += 1
            ids[(c, m)] = lid
            lines.append((lid, c, T))
            for r in rows:
                rec.append((r, c, x + noise_px * rng.standard_normal(), lid))
    fpilines = Table(rows=[(r, c, [1000.0, x, 1.5], lid, True) for r, c, x, lid in rec],
                     names=('row', 'chip', 'pars', 'lineid', 'success'))
    fpilinestr = Table(rows=lines, names=('id', 'chip', 'wave'))
    return fpilines, fpilinestr


def _arcs(rows, k=0.0, shifts=(0.0,), n=600, seed=2):
    """Synthetic arc lines: the true solution scaled by (1 + k), with one pixel shift per arc group.
    The arcs set the scale, so the anchored model is the truth times (1 + k), D = D_TRUE (1 + k)."""
    rng = np.random.default_rng(seed)
    out = dict(row=[], chip=[], pixel=[], pixelerr=[], wave=[], group=[])
    for g, sh in enumerate(shifts):
        for r in rows:
            for ichip in range(3):
                x = rng.uniform(20, 2027, n // (3 * len(rows)) + 1)
                # model at the FPI frame pixel x+shift is lambda; arc measured at x
                w = _true_wave(ichip, x + sh) * (1 + k)
                out['row'] += [r] * len(x); out['chip'] += [ichip] * len(x)
                out['pixel'] += list(x); out['pixelerr'] += [0.01] * len(x)
                out['wave'] += list(w); out['group'] += [g] * len(x)
    return {k: np.array(v) for k, v in out.items()}


# ---------------- switch ----------------

def test_fpiwave_default_is_lines(monkeypatch):
    monkeypatch.delenv('APOGEE_DRP_FPIWAVE', raising=False)
    monkeypatch.setitem(apogee_drp.config, 'fpiwave', {'apo': 'lines', 'lco': 'lines'})
    assert apogee_drp.fpiwave_method('apo') == 'lines'
    assert apogee_drp.fpiwave_method('lco') == 'lines'


def test_fpiwave_config_and_environment(monkeypatch):
    monkeypatch.delenv('APOGEE_DRP_FPIWAVE', raising=False)
    monkeypatch.setitem(apogee_drp.config, 'fpiwave', {'apo': 'physical', 'lco': 'lines'})
    assert apogee_drp.fpiwave_method('apo') == 'physical'
    assert apogee_drp.fpiwave_method('lco') == 'lines'
    monkeypatch.setenv('APOGEE_DRP_FPIWAVE', 'lines')               # one value for both
    assert apogee_drp.fpiwave_method('apo') == 'lines'
    monkeypatch.setenv('APOGEE_DRP_FPIWAVE', 'lco=physical')        # per observatory
    assert apogee_drp.fpiwave_method('lco') == 'physical'
    assert apogee_drp.fpiwave_method('apo') == 'physical'           # not named: config
    monkeypatch.setenv('APOGEE_DRP_FPIWAVE', 'apo=lines, lco=physical')
    assert apogee_drp.fpiwave_method('apo') == 'lines'
    assert apogee_drp.fpiwave_method('lco') == 'physical'
    monkeypatch.setenv('APOGEE_DRP_FPIWAVE', 'pca')
    with pytest.raises(ValueError):
        apogee_drp.fpiwave_method('apo')


def test_shipped_config_has_fpiwave_lines():
    from pathlib import Path
    import yaml
    path = Path(apogee_drp.__file__).parent / 'etc' / 'apogee_drp.yml'
    assert yaml.safe_load(path.read_text())['fpiwave'] == {'apo': 'lines', 'lco': 'lines'}


# ---------------- era tables ----------------

@pytest.mark.parametrize('obs,first,second,boundary', [('apo', 'N', 'N2', 60965), ('lco', 'S1', 'S2', 60690)])
def test_era_tables(obs, first, second, boundary):
    eras = fpiphys.load_eras(obs)
    assert [e['name'] for e in eras] == [first, second]
    assert fpiphys.select_era(eras, boundary - 1)['name'] == first
    assert fpiphys.select_era(eras, boundary)['name'] == second
    assert fpiphys.select_era(eras, 120000)['name'] == second       # outside: nearest era
    for e in eras:
        for ichip, c in enumerate('abc'):
            m = np.array(e['delta'][c]['m'])
            assert np.all(np.diff(m) > 0) and len(m) > 100
            d = fpiphys.delta_ms(e, ichip, m)
            assert np.all(np.isfinite(d)) and np.max(np.abs(d)) < 2000
            assert len(e['arccubic'][c]) == 4
            assert np.max(np.abs(fpiphys.arccubic_ms(e, ichip, np.arange(2048)))) < 2000
        # orders implied by the table overlap the APOGEE band
        assert 2 * e['D0'] / (np.min(e['delta']['a']['m']) + e['eps']) > 16800


# ---------------- model pieces ----------------

def test_fpi_orders_drops_duplicates_and_edges():
    era = _era()
    fpilines, fpilinestr = _peaks([10], era)
    m = fpiphys.fpi_orders(fpilines, fpilinestr, D_TRUE, EPS)
    T = {int(i): w for i, w in zip(fpilinestr['id'], fpilinestr['wave'])}
    expect = np.round(2 * D_TRUE / np.array([T[int(i)] for i in fpilines['lineid']]) - EPS)
    x = np.asarray(fpilines['pars'])[:, 1]
    inner = (x >= fpiphys.EDGEPIX) & (x <= 2047 - fpiphys.EDGEPIX)
    assert np.array_equal(m[inner], expect[inner])
    assert np.all(m[~inner] == -1)
    # two line ids with the same order on one chip: both dropped
    fpilinestr['wave'][1] = fpilinestr['wave'][0] * (1 + 1e-6)
    m2 = fpiphys.fpi_orders(fpilines, fpilinestr, D_TRUE, EPS)
    lid0, lid1 = fpilinestr['id'][0], fpilinestr['id'][1]
    assert np.all(m2[np.isin(fpilines['lineid'], [lid0, lid1])] == -1)


def test_fit_fiber_recovers_solution():
    era = _era()
    fpilines, fpilinestr = _peaks([5], era)
    m = fpiphys.fpi_orders(fpilines, fpilinestr, D_TRUE, EPS)
    ok = m > 0
    ch = np.searchsorted(fpiphys.CHIPS, np.asarray(fpilines['chip']).astype(str))[ok]
    x = np.asarray(fpilines['pars'])[ok, 1]
    T = 2 * D_TRUE / (m[ok] + EPS)
    p, co, good = fpiphys.fit_fiber(x, ch, T)
    assert good.all()
    pix = np.arange(2048.)
    for ichip in range(3):
        dv = C * (fpiphys.fiber_wave(p, co, ichip, pix) - _true_wave(ichip, pix)) / _true_wave(ichip, pix)
        assert np.max(np.abs(dv)) < 2.0          # m/s


def test_fit_fiber_clips_outlier():
    era = _era()
    fpilines, fpilinestr = _peaks([5], era)
    m = fpiphys.fpi_orders(fpilines, fpilinestr, D_TRUE, EPS)
    ok = m > 0
    ch = np.searchsorted(fpiphys.CHIPS, np.asarray(fpilines['chip']).astype(str))[ok]
    x = np.asarray(fpilines['pars'])[ok, 1].copy()
    T = 2 * D_TRUE / (m[ok] + EPS)
    k = np.where(ch == 1)[0][40]
    x[k] += 0.5                                   # a bad peak, ~6 km/s
    p, co, good = fpiphys.fit_fiber(x, ch, T)
    assert not good[k] and good.sum() == len(good) - 1


def test_anchor_recovers_D_and_shifts():
    era = _era()
    fpilines, fpilinestr = _peaks([3, 4], era)
    fibers = {}
    m = fpiphys.fpi_orders(fpilines, fpilinestr, D_TRUE, EPS)
    for r in (3, 4):
        s = (np.asarray(fpilines['row']) == r) & (m > 0)
        ch = np.searchsorted(fpiphys.CHIPS, np.asarray(fpilines['chip']).astype(str)[s])
        x = np.asarray(fpilines['pars'])[s, 1]
        fibers[r] = fpiphys.fit_fiber(x, ch, 2 * D_TRUE / (m[s] + EPS))[:2]
    arcs = _arcs([3, 4], k=2.0e-6, shifts=(0.0, -0.55), n=3000)
    a = fpiphys.anchor(arcs, fibers)
    assert abs(a['dD_over_D'] + 2.0e-6) < 2e-8      # < 6 m/s
    assert abs(a['shifts_px'][0]) < 2e-3 and abs(a['shifts_px'][1] + 0.55) < 2e-3
    assert fpiphys.anchor({k: v[:10] for k, v in arcs.items()}, fibers) is None   # too few lines


def test_physical_wavesol_end_to_end():
    cubic = [0.0, 30.0, -20.0, 15.0]                 # m/s, applied on every chip
    era = _era(delta=0.0, cubic=cubic)
    rows = [100, 150]
    fpilines, fpilinestr = _peaks(rows, era, noise_px=0.002)
    arcs = _arcs(rows, k=-1.5e-6, shifts=(0.01, -0.5), n=3000)
    wcoef, waves, ok, info = fpiphys.physical_wavesol(fpilines, fpilinestr, arcs, era, verbose=False)
    assert ok.sum() == 2 and ok[100] and ok[150]
    assert np.all(np.isnan(waves[:, 0, :]))          # unfitted fibers left empty for the caller
    pix = np.arange(2048.)
    for r in rows:
        for ichip in range(3):
            truth = _true_wave(ichip, pix) * (1 - 1.5e-6) * (1 + np.polyval(cubic, (pix - 1023.5) / 1024) / C)
            dv = C * (waves[ichip, r] - truth) / truth
            assert np.max(np.abs(dv[10:-10])) < 15.0
            # WAVEPARS reproduces WAVELENGTH (highest power first, as fpiwavesol)
            dpoly = C * (np.polyval(wcoef[ichip, :, r], pix) - waves[ichip, r]) / waves[ichip, r]
            assert np.max(np.abs(dpoly)) < 5.0
    assert abs(info['D'] / D_TRUE - 1 + 1.5e-6) < 1e-7


def test_spacing_correction_is_used():
    # peaks made with a spacing correction that changes along each chip: the same era recovers the truth
    era = _era()
    for c, (lo, hi) in zip('abc', ((-250.0, 150.0), (120.0, -180.0), (-90.0, 260.0))):
        era['delta'][c]['ms'] = [lo, hi]
    fpilines, fpilinestr = _peaks([7], era)
    arcs = _arcs([7], n=3000)
    pix = np.arange(2048.)
    _, waves, ok, _ = fpiphys.physical_wavesol(fpilines, fpilinestr, arcs, era, verbose=False)
    for ichip in range(3):
        dv = C * (waves[ichip, 7] - _true_wave(ichip, pix)) / _true_wave(ichip, pix)
        assert np.max(np.abs(dv[10:-10])) < 15.0


def test_constant_spacing_correction_is_absorbed_by_D():
    # a constant correction only rescales the comb; the arcs set the scale, so the answer is the same
    era = _era(delta=200.0)
    fpilines, fpilinestr = _peaks([7], era)
    arcs = _arcs([7], n=3000)
    _, w1, _, _ = fpiphys.physical_wavesol(fpilines, fpilinestr, arcs, era, verbose=False)
    _, w0, _, _ = fpiphys.physical_wavesol(fpilines, fpilinestr, arcs, _era(delta=0.0), verbose=False)
    assert np.max(np.abs(C * (w1[1, 7] - w0[1, 7]) / w0[1, 7])[10:-10]) < 15.0


def test_read_arclines(tmp_path):
    t = Table(dict(row=[1, 2, 3, 4], chip=[1, 2, 3, 2], pixel=[10., 20., 30., 3000.],
                   pixelerr=[.01] * 4, wave=[16000.] * 4, group=[0, 0, 1, 1],
                   frameid=[(60000 - 55562) * 10000 + 5] * 3 + [(59999 - 55562) * 10000 + 5],
                   failed=[0, 0, 0, 0], bad=[0, 0, 0, 0], peak=[500., 500., 50., 500.], used=[1, 1, 1, 1]))
    f = str(tmp_path / 'apWave-60000_lines.fits')
    t.write(f)
    a = fpiphys.read_arclines(f, 60000)
    assert list(a['row']) == [1, 2] and list(a['chip']) == [0, 1]   # weak line and other night dropped


# ---------------- pipeline hook ----------------

def test_physical_fpiwave_falls_back_without_arcs(tmp_path):
    from apogee_drp.apred import fpi
    wcoef = np.zeros((3, 5, 300)); waves = np.full((3, 300, 2048), 16000.)
    era = _era()
    fpilines, fpilinestr = _peaks([1], era)
    w2, wv2, hdr = fpi.physical_fpiwave(60000, 'apo', fpilines, fpilinestr,
                                        str(tmp_path / 'missing_lines.fits'), wcoef, waves)
    assert w2 is wcoef and wv2 is waves
    assert hdr['WAVEMETH'][0] == 'lines' and 'PHYSNOTE' in hdr


def test_physical_fpiwave_merges_fibers(tmp_path, monkeypatch):
    from apogee_drp.apred import fpi
    era = _era()
    rows = [50, 60]
    fpilines, fpilinestr = _peaks(rows, era)
    arcs = _arcs(rows, n=3000)
    t = Table(dict(row=arcs['row'], chip=arcs['chip'] + 1, pixel=arcs['pixel'], pixelerr=arcs['pixelerr'],
                   wave=arcs['wave'], group=arcs['group'],
                   frameid=np.full(len(arcs['row']), (60000 - 55562) * 10000 + 5),
                   failed=np.zeros(len(arcs['row']), int), bad=np.zeros(len(arcs['row']), int),
                   peak=np.full(len(arcs['row']), 500.), used=np.ones(len(arcs['row']), int)))
    lf = str(tmp_path / 'apWave-60000_lines.fits')
    t.write(lf)
    monkeypatch.setattr(fpiphys, 'load_eras', lambda obs, filename=None: [era])
    pix = np.arange(2048.)
    linewaves = np.zeros((3, 300, 2048))
    for ichip in range(3):
        linewaves[ichip, :, :] = _true_wave(ichip, pix)
    linewaves[:, 60, :] *= 1 + 5000.0 / C            # fiber 60's line-by-line solution is 5 km/s off
    linewcoef = np.ones((3, 5, 300))
    w2, wv2, hdr = fpi.physical_fpiwave(60000, 'apo', fpilines, fpilinestr, lf, linewcoef, linewaves)
    assert hdr['WAVEMETH'][0] == 'physical' and hdr['PHYSNFIB'][0] == 1
    assert np.max(np.abs(C * (wv2[1, 50] - _true_wave(1, pix)) / _true_wave(1, pix))[10:-10]) < 15
    assert np.array_equal(wv2[:, 60], linewaves[:, 60])     # too far from line-by-line: kept
    assert np.array_equal(wv2[:, 0], linewaves[:, 0])       # no FPI peaks: kept
    assert np.array_equal(w2[:, :, 0], linewcoef[:, :, 0])


def test_common_shift():
    pix = np.arange(2048.)
    ref = np.array([[_true_wave(c, pix)] * 4 for c in range(3)])
    s, ms = fpiphys.common_shift(ref + 0.03 * np.gradient(ref, axis=2), ref)
    assert abs(s - 0.03) < 1e-6
    disp = np.median(C * np.gradient(ref, axis=2) / ref)
    assert abs(ms - 0.03 * disp) < 1.0
    # a fiber that is off does not pull it
    bad = ref + 0.03 * np.gradient(ref, axis=2)
    bad = np.repeat(bad, 10, axis=1)
    bad[:, 0] *= 1 + 2000. / C
    s, ms = fpiphys.common_shift(bad, np.repeat(ref, 10, axis=1))
    assert abs(s - 0.03) < 1e-4


def test_physical_fpiwave_keeps_line_zero_point(tmp_path, monkeypatch):
    """The zero point is the line-by-line one; the fiber pattern is the physical one."""
    from apogee_drp.apred import fpi
    era = _era()
    rows = list(range(50, 61))
    fpilines, fpilinestr = _peaks(rows, era)
    arcs = _arcs(rows, n=6000)
    n = len(arcs['row'])
    lf = str(tmp_path / 'apWave-60000_lines.fits')
    Table(dict(row=arcs['row'], chip=arcs['chip'] + 1, pixel=arcs['pixel'], pixelerr=arcs['pixelerr'],
               wave=arcs['wave'], group=arcs['group'], frameid=np.full(n, (60000 - 55562) * 10000 + 5),
               failed=np.zeros(n, int), bad=np.zeros(n, int), peak=np.full(n, 500.),
               used=np.ones(n, int))).write(lf)
    monkeypatch.setattr(fpiphys, 'load_eras', lambda obs, filename=None: [era])
    pix = np.arange(2048.)
    truth = np.array([_true_wave(c, pix) for c in range(3)])
    linewaves = np.zeros((3, 300, 2048))
    offsets = {}
    for r in rows:
        offsets[r] = 40.0 * (-1) ** r if r > 50 else 0.0     # line-by-line fiber errors, m/s
        linewaves[:, r] = truth * (1 + offsets[r] / C) + 0.05 * np.gradient(truth, axis=1)
    w2, wv2, hdr = fpi.physical_fpiwave(60000, 'apo', fpilines, fpilinestr, lf,
                                        np.ones((3, 5, 300)), linewaves)
    assert hdr['PHYSNFIB'][0] == len(rows)
    disp = np.median(C * np.gradient(truth, axis=1) / truth)
    assert abs(hdr['PHYSZERO'][0] + 0.05 * disp) < 15          # model minus line-by-line
    want = truth + 0.05 * np.gradient(truth, axis=1)           # line-by-line zero, no fiber errors
    for r in rows:
        assert np.max(np.abs(C * (wv2[:, r] - want) / want)[:, 10:-10]) < 15
        for c in range(3):
            assert np.max(np.abs(np.polyval(w2[c, :, r], pix) - wv2[c, r])) < 1e-3
