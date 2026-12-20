"""visitcomb's "global" weighting (apStar row 1) must re-inflate the errors of
every SIG_SKYLINE (visit, pixel) by x10 after the 100-pixel median filter."""
import numpy as np
import pytest

rv = pytest.importorskip("apogee_drp.apred.rv")

SKY = 2**13  # any bit value; global_weight_err takes it as an argument
OTHER = 2**0


def _stack(nvisit=3, nwave=500):
    rng = np.random.default_rng(1)
    err = rng.uniform(0.01, 0.02, size=(nvisit, nwave))
    bitmask = np.zeros((nvisit, nwave), dtype=np.int64)
    flagged = [(0, 50), (0, 51), (1, 200), (2, 450), (2, 3)]
    for v, p in flagged:
        bitmask[v, p] |= SKY
        err[v, p] *= 10.0  # as visitcomb does before the filter
    bitmask[1, 10] |= OTHER  # a different bit: must not be inflated
    return err, bitmask, flagged


def test_skyline_pixels_reinflated_everywhere_and_only_there():
    from scipy.ndimage import median_filter
    err, bitmask, flagged = _stack()
    filtered = median_filter(err, [1, 100], mode="reflect")
    newerr = rv.global_weight_err(err, bitmask, SKY)
    ratio = newerr / filtered
    expected = np.ones_like(ratio)
    for v, p in flagged:
        expected[v, p] = 10.0
    np.testing.assert_allclose(ratio, expected)


def test_single_flagged_pixel_and_none():
    err, bitmask, _ = _stack()
    bitmask[:] = 0
    bitmask[1, 77] = SKY  # the old [bd[0],bd[1]] code raised IndexError here
    newerr = rv.global_weight_err(err, bitmask, SKY)
    assert np.count_nonzero(~np.isclose(
        newerr, rv.global_weight_err(err, 0 * bitmask, SKY))) == 1
