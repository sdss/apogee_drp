"""Tests for the QA and monitor fixes (apred/qa.py, apred/monitor.py).

These need the DRP environment (qa imports doppler, sdss_access, ...); they are
skipped when it is not importable.
"""
import os
import time

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

qa = pytest.importorskip('apogee_drp.apred.qa')
monitor = pytest.importorskip('apogee_drp.apred.monitor')


def test_isfps_cutovers():
    assert qa.isfps(59556, 'apo25m') is False
    assert qa.isfps(59557, 'apo25m') is True
    # LCO kept plates until 59808
    assert qa.isfps(59700, 'lco25m') is False
    assert qa.isfps(59809, 'lco25m') is True
    assert qa.isfps('61386') is True


class _FakeLoad:
    def __init__(self, hdul):
        self.hdul = hdul

    def apVisitSum(self, plate, mjd):
        return self.hdul


def _visitsum(tmp_path, nrows):
    tab = Table({'FIBERID': np.arange(nrows) + 1, 'HMAG': np.full(nrows, 10.0),
                 'SNR': np.full(nrows, 50.0)})
    fn = str(tmp_path / 'apVisitSum-1-61386.fits')
    if nrows == 0:
        # what rv writes for a visit with no apVisit spectra: an extension with no data
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU()]).writeto(fn, overwrite=True)
    else:
        tab.write(fn, overwrite=True)
    return fits.open(fn)


def test_loadvisitsum_rows(tmp_path):
    data, fn = qa.loadVisitSum(_FakeLoad(_visitsum(tmp_path, 5)), '1', '61386')
    assert len(data) == 5 and fn.endswith('apVisitSum-1-61386.fits')


def test_loadvisitsum_empty_extension(tmp_path):
    # this crashed makeObsPlots for 12 of 27 plates on 61386
    data, fn = qa.loadVisitSum(_FakeLoad(_visitsum(tmp_path, 0)), '1', '61386')
    assert data is None and fn is not None


def test_loadvisitsum_missing():
    assert qa.loadVisitSum(_FakeLoad(None), '1', '61386') == (None, None)


def test_apqa_skips_sky_plan(capsys):
    # runqa passes the mjd of apPlan-<plate>-<mjd>sky.yaml as '61386sky'
    assert qa.apqa(plate='28887', mjd='61386sky', telescope='apo25m') is None
    assert 'not a science visit plan' in capsys.readouterr().out


def _touch(path, mtime):
    open(path, 'w').close()
    os.utime(path, (mtime, mtime))


def test_newsumfiles(tmp_path):
    now = time.time()
    master = str(tmp_path / 'apogee-nCal.fits')
    _touch(master, now - 100)
    old = str(tmp_path / 'apQAcal-61385.fits')
    new = str(tmp_path / 'apQAcal-61386.fits')
    changed = str(tmp_path / 'apQAcal-61384.fits')
    for f, t in [(old, now - 200), (new, now - 200), (changed, now)]:
        _touch(f, t)
    tab = Table({'MJD': ['61384', '61385']})
    keep = monitor.newSumFiles([old, new, changed], master, tab, 'MJD',
                               lambda b: b.split('-')[-1].split('.')[0])
    assert sorted(os.path.basename(k) for k in keep) == ['apQAcal-61384.fits', 'apQAcal-61386.fits']


def test_newsumfiles_platesum_key(tmp_path):
    master = str(tmp_path / 'apogee-nSci.fits')
    _touch(master, time.time())
    files = [str(tmp_path / 'apPlateSum-28888-61386.fits'), str(tmp_path / 'apPlateSum-28889-61386.fits')]
    for f in files:
        _touch(f, time.time() - 50)
    tab = Table({'PLATE': [28888], 'MJD': [61386]})
    keep = monitor.newSumFiles(files, master, tab, ('PLATE', 'MJD'),
                               lambda b: '-'.join(b.replace('.fits', '').split('-')[1:3]))
    assert [os.path.basename(k) for k in keep] == ['apPlateSum-28889-61386.fits']


def test_newsumfiles_no_master(tmp_path):
    files = [str(tmp_path / 'a.fits')]
    assert list(monitor.newSumFiles(files, str(tmp_path / 'none.fits'), None, 'MJD', str)) == files


def test_writecalfits_keeps_dark(tmp_path):
    # a night with cals but no darks used to rewrite Cal.fits without the dark HDU
    fn = str(tmp_path / 'apogee-nCal.fits')
    cal = Table({'NAME': ['1', '2'], 'MJD': [1, 2]})
    dark = Table({'NAME': ['3'], 'MJD': [1]})
    monitor.writeCalFits(fn, cal, dark)
    cal2 = Table({'NAME': ['1', '2', '4'], 'MJD': [1, 2, 3]})
    monitor.writeCalFits(fn, cal2, fits.getdata(fn, 2))
    with fits.open(fn) as h:
        assert len(h) == 3
        assert len(h[1].data) == 3 and len(h[2].data) == 1


def _platesum(nexp, exptime=True):
    cols = {'IM': np.arange(nexp) + 1, 'TELESCOPE': ['apo25m'] * nexp, 'PLATE': [1] * nexp,
            'MJD': [61386] * nexp, 'DATEOBS': ['2026-12-13T05:00:00.000'] * nexp, 'NREADS': [47] * nexp}
    for c in ['SECZ', 'SEEING', 'MOONDIST', 'MOONPHASE', 'FWHM', 'GDRMS', 'DITHER', 'ZERO', 'ZERORMS',
              'ZERONORM', 'SNRATIO']:
        cols[c] = np.ones(nexp)
    for c in ['SKY', 'SN', 'SNC', 'ALTSN']:
        cols[c] = np.ones((nexp, 3))
    cols['NSN'] = np.ones(nexp, int)
    if exptime:
        cols['EXPTIME'] = np.full(nexp, 1000.0)
    t1 = fits.BinTableHDU(Table(cols)).data
    nf = 300
    hmag = np.linspace(7.0, 13.4, nf)
    t2 = fits.BinTableHDU(Table({'FIBERID': np.arange(nf) + 1, 'HMAG': hmag,
                                 'SN': np.repeat((100 * 10 ** (-0.2 * (hmag - 11)))[:, None, None], nexp, 1)
                                 * np.ones((1, 1, 3))})).data
    return t1, t2


def test_getsnrstruct2_bins():
    d1, d2 = _platesum(2)
    out = monitor.getSnrStruct2(d1, d2, 0, 'f', 'apPlateSum-1-61386.fits')
    binh = out['BINH'][0]
    # one mean H per bin (used to be a single value broadcast over all bins)
    assert np.all(np.diff(binh[binh > 0]) > 0)
    # S/N falls with magnitude
    sn = out['SNBINS'][0][:, 1]
    assert np.all(np.diff(sn[sn > 0]) < 0)


def test_getsnrstruct2_no_exptime():
    # platesums without EXPTIME used to hit an undefined name
    d1, d2 = _platesum(1, exptime=False)
    out = monitor.getSnrStruct2(d1, d2, 0, 'f', 'apPlateSum-1-61386.fits')
    assert out['EXPTIME'][0] == 0


def test_getscistruct_cart():
    d1, _ = _platesum(2)
    t = Table(d1)
    for c in ['HA', 'CART', 'PLUGID', 'SNRATIO', 'MOONDIST', 'MOONPHASE']:
        if c not in t.colnames:
            t[c] = ['7', '8'] if c in ('CART', 'PLUGID') else np.zeros(2)
    t['DESIGN_HA'] = np.zeros((2, 3))
    t['TELLFIT'] = np.zeros((2, 3, 6))
    out = monitor.getSciStruct(fits.BinTableHDU(t).data)
    assert list(np.char.strip(out['CART'].astype(str))) == ['7', '8']


def test_apfield_cached(monkeypatch):
    from apogee_drp.utils import apload
    calls = []
    def fake(plateid, loc=0, addloc=False, telescope='apo25m', fps=False):
        calls.append(plateid)
        return ('100451', 'SDSS-V', None)
    monkeypatch.setattr(apload, '_apfield', fake)
    monkeypatch.setattr(apload, '_apfield_cache', {})
    for i in range(5):
        assert apload.apfield(28888, telescope='apo25m', fps=True)[0] == '100451'
    apload.apfield(28907, telescope='apo25m', fps=True)
    assert calls == [28888, 28907]


def _exprows(cartid):
    """A minimal <mjd>exp table (two exposures) with the given CARTID column."""
    t = Table()
    t['MJD'] = [61403, 61403]
    t['DATEOBS'] = ['2026-12-29T01:00:00', '2026-12-29T01:10:00']
    for c in ['JD', 'RA', 'DEC', 'SEEING', 'ALT', 'LN2LEVEL', 'DITHPIX', 'TRACEDIST']:
        t[c] = np.zeros(2)
    for c in ['NUM', 'NFRAMES', 'PLATEID', 'QRTZ', 'THAR', 'UNE']:
        t[c] = np.zeros(2, int)
    t['IMAGETYP'] = ['Object', 'DomeFlat']
    t['FFS'] = ['0 0 0 0 0 0 0 0', '1 1 1 1 1 1 1 1']
    t['CARTID'] = cartid
    t['MED'] = np.zeros((2, 3, 300))
    return fits.BinTableHDU(t).data


@pytest.mark.parametrize('cartid, expect', [(['FPS', '7'], ['FPS', '7']), ([0, 12], ['0', '12'])])
def test_getexpstruct_cartid(cartid, expect):
    # CARTID used to be str() of the whole column, the same junk fragment in every row
    out = monitor.getExpStruct(_exprows(cartid))
    assert list(np.char.strip(out['CARTID'].astype(str))) == expect
    # the monitor rebuilds the whole master through getExpStruct each night: must be stable
    again = monitor.getExpStruct(fits.BinTableHDU(Table(out)).data)
    assert list(np.char.strip(again['CARTID'].astype(str))) == expect
