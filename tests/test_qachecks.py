"""Tests for the post-processing checks (apred/qachecks.py) and the dashboard export (apred/qadash.py)."""
import json
import os

import numpy as np
import pytest
from astropy.io import fits

qachecks = pytest.importorskip('apogee_drp.apred.qachecks')
qadash = pytest.importorskip('apogee_drp.apred.qadash')


@pytest.fixture(autouse=True)
def _calfiles(monkeypatch):
    """ Read the badfiber rows of this checkout, not of an installed copy. """
    monkeypatch.setenv('APOGEE_DRP_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _t1(sn, zero=(19.0, 19.0)):
    n = len(sn)
    cols = [fits.Column(name='IM', format='J', array=np.arange(n) + 1),
            fits.Column(name='ZERO', format='E', array=np.array(zero)),
            fits.Column(name='EXPTIME', format='E', array=np.full(n, 457.)),
            fits.Column(name='SECZ', format='E', array=np.full(n, 1.2)),
            fits.Column(name='SN', format='3E', array=np.array([[s, s, s] for s in sn]))]
    return fits.BinTableHDU.from_columns(cols).data


def _t2(sn=None):
    # lower-case names, as in apPlateSum HDU2
    sn = np.full((2, 2, 3), 20.) if sn is None else sn
    cols = [fits.Column(name='fiberid', format='J', array=np.array([1, 2])),
            fits.Column(name='objtype', format='10A', array=np.array(['STAR', 'SKY'])),
            fits.Column(name='sn', format='6E', dim='(3,2)', array=sn)]
    return fits.BinTableHDU.from_columns(cols).data


def _t3(vsn):
    return fits.BinTableHDU.from_columns([fits.Column(name='SN', format='3E', array=np.array([[vsn] * 3]))]).data


def test_visit_sn_dither_grid():
    # two exposures of S/N 23.7 and 21.4 -> 31.9 on the native grid, 22.6 per pixel on the 4096 grid
    t1 = _t1([23.7, 21.4])
    f = qachecks.check_platesum('1', t1, _t2(), _t3(20.7), npix=4096)
    assert not [o for o in f if o['check'] == 'visit_sn_low']
    f = qachecks.check_platesum('1', t1, _t2(), _t3(20.7), npix=2048)
    assert [o for o in f if o['check'] == 'visit_sn_low']


def test_fiber_exposure_drop_lowercase_columns():
    sn = np.full((2, 2, 3), 20.)
    sn[0, 1, :] = 3.                    # fiber 1 drops in the 2nd exposure
    f = qachecks.check_platesum('1', _t1([20, 20]), _t2(sn), None)
    d = [o for o in f if o['check'] == 'fiber_exposure_drop']
    assert len(d) == 1 and d[0]['fiber'] == 1 and d[0]['im'] == 2


def test_zero_drop():
    f = qachecks.check_platesum('1', _t1([20, 20, 20], zero=(19.0, 19.0, 18.2)), _t2(), None)
    z = [o for o in f if o['check'] == 'zero_drop']
    assert len(z) == 1 and z[0]['im'] == 3


def test_tidy_no_targets_and_known_fibers():
    f = qachecks._f
    out = [f('warn', 'no_visits', 'x', plate='10', value=0, expected=0),
           f('warn', 'exposure_sn_missing', 'x', plate='10'),
           f('warn', 'bad_spectrum', 'x', plate='11', fiber=21),     # known bad FPS fiber
           f('warn', 'bad_spectrum', 'x', plate='11', fiber=22),
           f('warn', 'no_visits', 'x', plate='12', value=0, expected=150)]
    res = qachecks._tidy(out, '61386', 'apo25m')
    lev = {(o['check'], o['plate'], o['fiber']): o['level'] for o in res}
    assert ('exposure_sn_missing', '10', None) not in lev
    assert lev[('no_visits', '10', None)] == 'info'
    assert lev[('bad_spectrum', '11', 21)] == 'info'
    assert lev[('bad_spectrum', '11', 22)] == 'warn'
    assert lev[('no_visits', '12', None)] == 'warn'
    # the list depends on the date and the site
    assert qachecks._known_bad(273, 58100, 'apo25m') and not qachecks._known_bad(21, 58000, 'apo25m')


def test_tidy_merges_fiber_across_plates():
    f = qachecks._f
    out = [f('warn', 'dead_fiber', 'fiber dead', plate=str(p), fiber=88, value=0.01) for p in (1, 2, 3)]
    out += [f('warn', 'dead_fiber', 'fiber dead', plate='1', fiber=99, value=0.02),
            f('warn', 'fiber_exposure_drop', 'drop', plate='1', im=5, fiber=88)]
    res = qachecks._tidy(out, '61386', 'apo25m')
    d88 = [o for o in res if o['check'] == 'dead_fiber' and o['fiber'] == 88]
    assert len(d88) == 1 and d88[0]['plate'] is None and '3 plates: 1 2 3' in d88[0]['message']
    assert [o['plate'] for o in res if o['fiber'] == 99] == ['1']          # one plate: kept as is
    assert any(o['check'] == 'fiber_exposure_drop' for o in res)           # per-exposure: kept


class _Load:
    """ Stand-in for ApLoad with one flat: light=1 except where given. """
    def __init__(self, telescope, light, exptype='DOMEFLAT'):
        self.telescope = telescope
        flux = np.full((300, 50), 100.)
        for fiber, val in light.items():
            flux[300 - fiber] *= val
        header = fits.Header({'EXPTYPE': exptype})
        self.hdus = {'b': [fits.PrimaryHDU(header=header), fits.ImageHDU(flux)]}

    def ap1D(self, num):
        return self.hdus


def test_throughput_against_badfiber_list():
    dark = {f: 0.0 for f in (21, 25, 42, 75, 88, 225)}
    # all dark fibers are listed or FPI fibers
    assert qachecks.check_throughput(_Load('apo25m', dark), 58240013) == []
    # a new dead fiber, and a listed one that works again
    light = dict(dark)
    light.pop(42)
    light[100] = 0.01
    out = qachecks.check_throughput(_Load('apo25m', light), 58240013)
    assert {(o['check'], o['fiber']) for o in out} == {('dead_fiber', 100), ('listed_fiber_has_light', 42)}
    # _tidy must not lower the second one because the fiber is listed
    assert {o['level'] for o in qachecks._tidy(out, 61386, 'apo25m')} == {'warn'}
    # the quartz lamp can't show that a robot-side break is fixed
    out = qachecks.check_throughput(_Load('apo25m', light, 'QUARTZFLAT'), 58240013)
    assert [o['check'] for o in out] == ['dead_fiber']
    # LCO has its own list
    lco = {f: 0.0 for f in (77, 82, 119, 131, 213)}
    assert qachecks.check_throughput(_Load('lco25m', lco), 58080010) == []


def test_history_ignores_zero(tmp_path):
    rng = np.random.default_rng(1)
    m = np.repeat(np.arange(61350, 61385), 2)
    z = 19.0 + 0.05 * rng.standard_normal(len(m))
    sci = tmp_path / 'sci.fits'
    fits.BinTableHDU.from_columns([fits.Column(name='MJD', format='J', array=m),
                                   fits.Column(name='ZERO', format='E', array=z)]).writeto(sci)
    assert qachecks.check_history('61386', [19.0, 18.95], str(sci), 'apo25m') == []
    assert qachecks.check_history('61386', [17.5, 17.6], str(sci), 'apo25m')[0]['check'] == 'zero_vs_history'


def test_write_json_clean(tmp_path):
    out = tmp_path / 'a.json'
    qadash._write_json(str(out), {'x': qadash._clean(np.array([1.0, np.nan, np.inf]))})
    assert json.load(open(out))['x'] == [1.0, None, None]
