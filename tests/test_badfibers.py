"""Tests for the shared lookup of dead and weak fibers (apred/badfibers.py)."""
import os

import numpy as np
import pytest

badfibers = pytest.importorskip('apogee_drp.apred.badfibers')
index = pytest.importorskip('apogee_drp.apred.cal.index')

CALDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'cal')


@pytest.fixture(autouse=True)
def _calfiles(monkeypatch):
    """ Read the badfiber rows of this checkout, not of an installed copy. """
    monkeypatch.setenv('APOGEE_DRP_DIR', os.path.dirname(os.path.dirname(CALDIR)))


@pytest.mark.parametrize('telescope,name', [('apo25m', 'apogee-n.par'), ('lco25m', 'apogee-s.par')])
def test_same_as_getcal(telescope, name):
    # the plan files are made with getcal, so both must give the same fibers
    for mjd in (57100, 57180, 58000, 58100, 59600, 59900, 60600, 60850, 61000, 61386):
        val = index.getcal(os.path.join(CALDIR, name), mjd, verbose=False)['badfiber']
        want = set() if val is None else {int(f) for f in np.atleast_1d(val) if int(f) > 0}
        assert badfibers.dead_fibers(mjd, telescope) == want


def test_dead_and_weak_are_separate():
    for telescope in ('apo25m', 'lco25m'):
        for mjd in range(55600, 61500, 5):
            assert not badfibers.dead_fibers(mjd, telescope) & badfibers.weak_fibers(mjd, telescope)


def test_fiber_status():
    assert badfibers.fiber_status(42, 'apo25m') == ('dead', ['dead 58037', 'dead since 61176'])
    assert badfibers.fiber_status(18, 'apo25m') == ('weak', ['dead 57178-57230', 'weak since 59556'])
    assert badfibers.fiber_status(32, 'apo25m') == ('normal', ['dead 58037', 'dead 60417-60932'])
    assert badfibers.fiber_status(100, 'apo25m') == ('normal', [])
    assert badfibers.fiber_status(131, 'lco25m') == ('dead', ['dead since 59853'])


def test_fpi_fibers():
    assert badfibers.fpi_fibers(59556, 'apo25m') == set()
    assert badfibers.fpi_fibers(61386, 'apo25m') == {75, 225}
    assert badfibers.fpi_fibers(61370, 'lco25m') == {82, 213}


def test_unknown_telescope():
    assert badfibers.dead_fibers(61386, 'apo1m') == set()
