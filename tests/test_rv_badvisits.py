"""A star with one unusable visit must still get RVs for its good visits.

The rows of the bad visits used to be written to the rv_visit table before
the star's row existed in the star table, which raised an IndexError and lost
the RVs of the good visits.
"""
import types

import numpy as np
import pytest

from apogee_drp.apred import rv


class FakeDB:
    """In-memory stand-in for apogeedb.DBSession with the three tables that doppler_rv() uses."""

    visits = None
    star = []
    rv_visit = []

    def query(self, table=None, cols='*', where=None, **kwargs):
        """Return the visits, or the star rows as the real query does ([] if there are none)."""
        if table == 'visit':
            return FakeDB.visits.copy()
        if not FakeDB.star:
            return np.array([])
        return np.array([(1, FakeDB.star[-1]['starver'][0])], dtype=[('pk', int), ('starver', 'U50')])

    def ingest(self, table, cat, **kwargs):
        """Keep the rows that were written."""
        getattr(FakeDB, table).append(cat)

    def close(self):
        """Nothing to close."""


def make_visits(snr):
    """Rows of the visit table for one star, with one visit per S/N value."""
    ints = ['pk', 'mjd', 'fiberid', 'visitflag', 'catalogid', 'sdss_id', 'gaia_sourceid', 'sdssv_apogee_target0',
            'brightneicount', 'brightneiflag', 'healpix']
    floats = ['snr', 'hmag', 'ra', 'dec', 'glon', 'glat', 'jmag', 'jerr', 'herr', 'kmag', 'kerr', 'pmra', 'pmdec',
              'gaia_plx', 'gaia_plx_error', 'gaia_pmra', 'gaia_pmra_error', 'gaia_pmdec', 'gaia_pmdec_error',
              'gaia_gmag', 'gaia_gerr', 'gaia_bpmag', 'gaia_bperr', 'gaia_rpmag', 'gaia_rperr', 'brightneifluxfrac',
              'ra_sdss_id', 'dec_sdss_id']
    strs = ['apogee_id', 'telescope', 'apred_vers', 'file', 'field', 'visitflags', 'src_h', 'gaia_release',
            'firstcarton', 'targflags', 'sdss5_target_pks', 'sdss5_target_catalogids', 'sdss5_target_carton_pks',
            'sdss5_target_cartons', 'sdss5_target_flagshex', 'cadence', 'program', 'category', 'pm_src', 'created',
            'plate']
    dt = [(n, int) for n in ints]+[(n, float) for n in floats]+[(n, 'U60') for n in strs]
    v = np.zeros(len(snr), dtype=dt)
    v['pk'] = np.arange(len(snr))+1
    v['mjd'] = 61000+np.arange(len(snr))
    v['snr'] = snr
    v['hmag'] = 11.0
    v['healpix'] = 5
    v['apogee_id'], v['telescope'], v['apred_vers'] = '2M00000000+0000000', 'apo25m', 'daily'
    v['file'] = ['apVisit-%d.fits' % i for i in range(len(snr))]
    return v


@pytest.fixture
def fakedb(monkeypatch, tmp_path):
    """doppler_rv() with a fake database and without Doppler, visit combination and plots."""
    FakeDB.star, FakeDB.rv_visit = [], []
    monkeypatch.setattr(rv.apogeedb, 'DBSession', FakeDB)
    monkeypatch.setattr(rv.plan, 'getgitvers', lambda: 'test')
    monkeypatch.setattr(rv.apload, 'ApLoad', lambda **kw: types.SimpleNamespace(
        filename=lambda *a, **k: str(tmp_path/'stars'/'apStar-test.fits')))
    monkeypatch.setenv('MWM_ROOT', str(tmp_path))
    monkeypatch.setattr(rv.qa, 'apStarPlots', lambda **kw: None)
    monkeypatch.setattr(rv.qa, 'makeStarHTML', lambda **kw: None)
    monkeypatch.setattr(rv, 'visitcomb', lambda *a, **k: types.SimpleNamespace(header={'SNR': 50.0}))
    return FakeDB


def fake_dorv(visits, starver, **kwargs):
    """Doppler results with an RV of 10 km/s for each visit it is given."""
    names = ['vrel', 'vrelerr', 'vhelio', 'xcorr_vrel', 'xcorr_vrelerr', 'xcorr_vhelio', 'bc', 'ccpfwhm', 'autofwhm',
             'chisq', 'teff', 'tefferr', 'logg', 'loggerr', 'feh', 'feherr']
    out = np.zeros(len(visits), dtype=[('filename', 'U60')]+[(n, float) for n in names])
    out['filename'] = visits['file']
    out['vrel'] = out['vhelio'] = out['xcorr_vrel'] = out['xcorr_vhelio'] = 10.0
    out['teff'], out['logg'] = 5000.0, 3.0
    return {n: 0.0 for n in names}, out, [None]*len(visits)


def test_good_visits_kept_when_one_visit_is_bad(fakedb, monkeypatch):
    fakedb.visits = make_visits([60.0, 1.5, 80.0])   # the second one is below the S/N cut
    monkeypatch.setattr(rv, 'dorv', fake_dorv)
    rv.doppler_rv('2M00000000+0000000', 'daily', 'apo25m')
    assert len(fakedb.star) == 1
    good, bad = fakedb.rv_visit
    assert list(good['visit_pk']) == [1, 3] and np.all(good['vrel'] == 10.0)
    assert list(bad['visit_pk']) == [2]
    assert np.all(bad['visitflag'].astype(int) & rv.bitmask.StarBitMask().getval('RV_FAIL'))
    assert np.all(good['star_pk'] == 1) and np.all(bad['star_pk'] == 1)


def test_doppler_failure_has_a_clear_message(fakedb, monkeypatch):
    fakedb.visits = make_visits([60.0])
    monkeypatch.setattr(rv, 'dorv', lambda *a, **k: None)
    with pytest.raises(RuntimeError, match='No Doppler results'):
        rv.doppler_rv('2M00000000+0000000', 'daily', 'apo25m')
