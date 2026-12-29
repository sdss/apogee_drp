"""Bitmask values must combine with flag arrays and scalars under NumPy 1.x (Utah
production, 1.19) and NumPy 2: the operations rv.py does on visit/star flags."""
import numpy as np

from apogee_drp.utils import bitmask


def test_star_flag_operations():
    sm = bitmask.StarBitMask()
    rvfail = sm.getval('RV_FAIL')
    names = ['RV_REJECT', 'RV_SUSPECT']
    for dt in (np.uint64, np.int64, np.int32):
        flag = np.full(4, sm.getval('RV_FAIL') | sm.getval('RV_REJECT'), dtype=dt)
        flag |= rvfail
        flag &= bitmask.notbits(rvfail, flag)            # rv.py doppler_rv reset
        assert flag.dtype == dt
        assert np.all(flag == sm.getval('RV_REJECT'))
        flag[1] &= bitmask.notbits(sm.getval(names), flag)  # element, as in visitcomb
        assert flag[1] == 0
        v = flag[0] & bitmask.notbits(sm.getval(names), flag[0])   # scalar row value
        assert v == 0
    starflag = np.uint64(0)
    starflag |= rvfail                                    # rv.py RV_FAIL star flag
    starflag |= np.uint64(0) & bitmask.notbits(rvfail, np.uint64(0))
    assert int(starflag) == int(rvfail)


def test_pixel_badval_selections():
    pm = bitmask.PixelBitMask()
    bad = pm.badval() | pm.getval('SIG_SKYLINE')
    m = np.array([0, 1, -2**15, 2**14], dtype=np.int16)   # bit 15 set
    sel = m.astype(np.int64) & bad
    assert sel.dtype == np.int64
    uflag = np.zeros(3, np.uint64)
    assert np.all((uflag & sm_badval()) == 0)
    assert np.all((uflag.astype(np.int64) & sm_badval()) == 0)   # rv.py doppler_rv selection


def sm_badval():
    return bitmask.StarBitMask().badval()
