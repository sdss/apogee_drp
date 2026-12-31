"""Tests that listed bad fibers lose their target also when apPlateData is read back."""
import numpy as np
import pytest
from astropy.table import Table

platedata = pytest.importorskip('apogee_drp.utils.platedata')


def _fiber():
    """ Fiber table as in an apPlateData file: every fiber has a star. """
    t = Table()
    t['fiberid'] = 300 - np.arange(300)
    t['spectrographid'] = np.full(300, 2)
    t['objtype'] = np.full(300, 'STAR', dtype='U10')
    t['holetype'] = np.full(300, 'OBJECT', dtype='U10')
    t['hmag'] = np.full(300, 11.5)
    t['mag'] = np.full((300, 5), 11.5)
    t['too'] = np.zeros(300, dtype=bool)
    return t


@pytest.mark.parametrize('bad,want', [([21, 25, 42, 88], {21, 25, 42, 88}), (25, {25}), (0, set()), (None, set())])
def test_getdata_applies_badfiber_to_saved_file(tmp_path, monkeypatch, bad, want):
    class Load:
        instrument = 'apogee-n'

        def __init__(self, **kwargs):
            pass

        def filename(self, root, **kwargs):
            return str(tmp_path / ('ap%s-1-58000.yaml' % root))

    monkeypatch.setattr(platedata.apload, 'ApLoad', Load)
    for name in ('MAPPER_DATA_N', 'APOGEE_DATA_N', 'APOGEE_DATA_S'):
        monkeypatch.setenv(name, str(tmp_path))
    # mkplan saves the file without the bad fibers
    saved = str(tmp_path / 'apPlateData-1-58000.fits')
    platedata.save(saved, {'plate': 1, 'mjd': 58000, 'fiberdata': _fiber()})
    fiber = platedata.getdata(1, 58000, 'daily', 'apo25m', badfiberid=bad)['fiberdata']
    gone = {300 - i for i in np.where(fiber['fiberid'] == -1)[0]}
    assert gone == want
    for f in want:
        assert fiber['spectrographid'][300 - f] == -1
        # faint, so the sky subtraction does not take it for a bright neighbor
        assert fiber['hmag'][300 - f] == 99.99 and np.all(fiber['mag'][300 - f] == 99.99)
        assert str(fiber['objtype'][300 - f]).strip() == ''
    # every other fiber is untouched
    keep = [i for i in range(300) if 300 - i not in want]
    for c in fiber.colnames:
        assert np.array_equal(np.array(fiber[c])[keep], np.array(_fiber()[c])[keep])
    # the file keeps every fiber, so a fiber taken off the list comes back
    assert np.sum(platedata.read(saved)['fiberdata']['fiberid'] == -1) == 0
