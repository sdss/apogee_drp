"""Tests for the QA crash fixes pulled into the Jan 2027 release (apred/qa.py).

On 61386 production QA crashed for 12 of 27 configurations (no APOGEE targets, so an
empty apVisitSum), for the sky plan ('61386sky'), and in makeNightQA when the first or
last plate had no throughput plots.  These need the DRP environment (qa imports doppler,
sdss_access, ...); they are skipped when it is not importable.
"""
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

qa = pytest.importorskip('apogee_drp.apred.qa')


class _FakeLoad:
    def __init__(self, hdul):
        self.hdul = hdul

    def apVisitSum(self, plate, mjd):
        return self.hdul


def _visitsum(tmp_path, nrows):
    fn = str(tmp_path / 'apVisitSum-1-61386.fits')
    if nrows == 0:
        # what is written for a configuration with no APOGEE targets: an extension with no rows
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU()]).writeto(fn, overwrite=True)
    else:
        Table({'FIBERID': np.arange(nrows) + 1, 'HMAG': np.full(nrows, 10.0)}).write(fn, overwrite=True)
    return fits.open(fn)


def test_loadvisitsum_rows(tmp_path):
    data, fn = qa.loadVisitSum(_FakeLoad(_visitsum(tmp_path, 5)), '1', '61386')
    assert len(data) == 5 and fn.endswith('apVisitSum-1-61386.fits')


def test_loadvisitsum_empty(tmp_path):
    # the original code did Vsum[1].data['FIBERID'] on this and crashed in makeObsPlots
    data, fn = qa.loadVisitSum(_FakeLoad(_visitsum(tmp_path, 0)), '1', '61386')
    assert data is None and fn is not None


def test_loadvisitsum_missing():
    assert qa.loadVisitSum(_FakeLoad(None), '1', '61386') == (None, None)


def test_apqa_skips_sky_plan(capsys):
    # runqa passes the mjd of apPlan-<plate>-<mjd>sky.yaml as '61386sky' (int() crashed)
    assert qa.apqa(plate='28887', mjd='61386sky', telescope='apo25m') is None
    assert 'not a science visit plan' in capsys.readouterr().out


def test_tputplatefiles(tmp_path):
    files = []
    for k, has in enumerate([False, True, True, False]):
        d = tmp_path / ('p%d' % k)
        (d / 'plots').mkdir(parents=True)
        if has:
            (d / 'plots' / 'apTput-123.png').write_text('')
        files.append(str(d / ('apPlateSum-%d-61386.fits' % k)))
    # first and last plates have no throughput plots: use the 2nd and 3rd
    t = qa.tputPlateFiles(files, 'ap')
    assert t[0] == files[1] and t[-1] == files[2]
    # none have plots: fall back to the first file instead of an IndexError
    assert qa.tputPlateFiles([files[0], files[3]], 'ap') == [files[0]]
