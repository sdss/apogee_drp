"""The lsf builder uses the fpiid column only when DailyLSF is on or lsffpi asks for it."""

import numpy as np
import pytest

import apogee_drp
from apogee_drp.apred import makecal as makecal_module


class FakeLoad:
    apred = 'test'
    telescope = 'apo25m'

    def product_exists(self, product, name):
        return True          # no multiwave/psf dependencies to build

    def cmjd(self, exposure):
        return 60916


LSF_TABLE = np.array(
    [(60916, 99999, '53780015', '53780015', 53780002, 53780008)],
    dtype=[('mjd1', int), ('mjd2', int), ('name', 'U50'), ('frames', 'U100'),
           ('psfid', int), ('fpiid', int)],
)


def run_lsf_builder(monkeypatch, table, dailylsf, extra=None):
    monkeypatch.delenv('APOGEE_DRP_DAILYLSF', raising=False)
    monkeypatch.setitem(apogee_drp.config, 'dailylsf', dailylsf)
    calls = []
    monkeypatch.setattr('apogee_drp.apred.cal.lsf.build_lsf',
                        lambda frames, waveid, **kw: calls.append(kw))
    monkeypatch.setattr(makecal_module.CalibrationContext, 'calibrations',
                        lambda self, mjd: {'multiwaveid': 53780001})
    context = makecal_module.CalibrationContext(
        load=FakeLoad(), calfile='unused.par', allcaldict={'lsf': table},
        extra=extra or {})
    makecal_module.BUILDERS['lsf'].function('53780015', context)
    assert len(calls) == 1
    return calls[0]['fpiid']


def test_lsf_ignores_fpiid_when_dailylsf_is_off(monkeypatch):
    assert run_lsf_builder(monkeypatch, LSF_TABLE, dailylsf=False) is None


def test_lsf_uses_fpiid_when_dailylsf_is_on(monkeypatch):
    assert run_lsf_builder(monkeypatch, LSF_TABLE, dailylsf=True) == 53780008


@pytest.mark.parametrize('dailylsf', [False, True])
def test_lsf_without_fpiid_column_is_airglow_only(monkeypatch, dailylsf):
    table = LSF_TABLE[['mjd1', 'mjd2', 'name', 'frames', 'psfid']]
    assert run_lsf_builder(monkeypatch, table, dailylsf=dailylsf) is None


@pytest.mark.parametrize('dailylsf,expected', [(False, 0), (True, 53780008)])
def test_lsf_fpiid_accepts_dict_rows(monkeypatch, dailylsf, expected):
    monkeypatch.delenv('APOGEE_DRP_DAILYLSF', raising=False)
    monkeypatch.setitem(apogee_drp.config, 'dailylsf', dailylsf)
    row = {'name': '53780015', 'psfid': 53780002, 'fpiid': 53780008}
    assert makecal_module._lsf_fpiid(row) == expected


@pytest.mark.parametrize('dailylsf', [False, True])
def test_lsffpi_overrides_the_dailylsf_switch(monkeypatch, dailylsf):
    assert run_lsf_builder(monkeypatch, LSF_TABLE, dailylsf, {'lsffpi': True}) == 53780008
    assert run_lsf_builder(monkeypatch, LSF_TABLE, dailylsf, {'lsffpi': False}) is None


def test_lsffpi_without_an_fpi_exposure_is_an_error(monkeypatch):
    table = LSF_TABLE.copy()
    table['fpiid'] = 0
    for rows in (table, LSF_TABLE[['mjd1', 'mjd2', 'name', 'frames', 'psfid']]):
        with pytest.raises(ValueError, match='no FPI exposure'):
            run_lsf_builder(monkeypatch, rows, False, {'lsffpi': True})


MULTIWAVE_TABLE = np.array(
    [(60916, 99999, '53780001', '53640000,53640001')],
    dtype=[('mjd1', int), ('mjd2', int), ('name', 'U50'), ('frames', 'U100')],
)


@pytest.mark.parametrize('wing', [None, 'table', 'measure'])
def test_lsf_passes_wing_mode_and_era_arcs(monkeypatch, wing):
    calls = []
    monkeypatch.setattr('apogee_drp.apred.cal.lsf.build_lsf',
                        lambda frames, waveid, **kw: calls.append(kw))
    monkeypatch.setattr(makecal_module.CalibrationContext, 'calibrations',
                        lambda self, mjd: {'multiwaveid': 53780001})
    context = makecal_module.CalibrationContext(
        load=FakeLoad(), calfile='unused.par',
        allcaldict={'lsf': LSF_TABLE, 'multiwave': MULTIWAVE_TABLE},
        extra={} if wing is None else {'wing': wing})
    makecal_module.BUILDERS['lsf'].function('53780015', context)
    assert calls[0]['wing'] == (wing or 'free')
    if wing == 'measure':
        assert calls[0]['wing_arcs'] == [53640000, 53640001]
    else:
        assert calls[0]['wing_arcs'] is None
