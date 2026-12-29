"""Tests for the normalized median-stack master flat (build_flat nrep=0)."""
import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred.cal import flat as F
from apogee_drp.utils.bitmask import PixelBitMask

BADPIX = PixelBitMask().getval("BADPIX")


def _frames(n=15, level_spread=3.0, seed=1):
    rng = np.random.default_rng(seed)
    truth = 1 + 0.02 * rng.standard_normal((64, 64))
    frames = [truth * rng.uniform(1, level_spread) * 1000 * (1 + 0.001 * rng.standard_normal((64, 64)))
              for _ in range(n)]
    return truth, frames


def test_median_stack_recovers_pixel_response_despite_lamp_levels():
    truth, frames = _frames()
    flat, err, n = F.median_stack_flat(frames, norm_slice=np.s_[:, :])
    ratio = flat / truth
    assert np.std(ratio / np.median(ratio)) < 0.001
    assert np.all(n == 15)
    assert 0.0001 < np.median(err) < 0.001


def test_median_stack_ignores_masked_zero_and_nan_pixels():
    truth, frames = _frames(n=5)
    masks = [np.zeros((64, 64), np.uint32) for _ in frames]
    masks[0][3, 3] = BADPIX
    frames[1][4, 4] = 0
    frames[2][5, 5] = np.nan
    for f in frames:
        f[6, 6] = 0                       # bad in every frame
    flat, err, n = F.median_stack_flat(frames, masks, norm_slice=np.s_[:, :])
    assert n[3, 3] == 4 and n[4, 4] == 4 and n[5, 5] == 4 and n[7, 7] == 5
    assert n[6, 6] == 0 and np.isnan(flat[6, 6])
    # a cosmic-ray-like bit that is not BADPIX does not exclude the pixel
    masks[0][8, 8] = 2
    _, _, n2 = F.median_stack_flat(frames, masks, norm_slice=np.s_[:, :])
    assert n2[8, 8] == 5


def test_median_stack_rejects_outlier_frame():
    truth, frames = _frames(n=9)
    frames[0][10, 10] *= 3                # e.g. persistence in one frame
    flat, _, _ = F.median_stack_flat(frames, norm_slice=np.s_[:, :])
    assert abs(flat[10, 10] / truth[10, 10] / np.median(flat / truth) - 1) < 0.005


def test_median_stack_validates_input():
    with pytest.raises(ValueError):
        F.median_stack_flat([])
    with pytest.raises(ValueError):
        F.median_stack_flat([np.ones((4, 4)), np.ones((5, 5))])
    with pytest.raises(ValueError):
        F.median_stack_flat([np.zeros((4, 4))], norm_slice=np.s_[:, :])


class _Load:
    """Minimal ApLoad stand-in: frames and flats held in memory."""
    def __init__(self, frames, flats):
        self.frames, self.flats = frames, flats

    def frame(self, num):
        return self.frames[num]

    def filename(self, kind, num=None, chip=None):
        return (kind, num, chip)


def test_stack_flat_frames_undoes_nightly_flat_field(monkeypatch):
    rng = np.random.default_rng(3)
    shape = F.DETECTOR_SHAPE
    truth = {c: (1 + 0.01 * rng.standard_normal(shape)).astype(np.float32) for c in F.CHIPS}
    old = {c: (1 + 0.01 * rng.standard_normal(shape)).astype(np.float32) for c in F.CHIPS}
    frames = {}
    for i, num in enumerate((101, 102, 103)):
        frames[num] = {}
        for c in F.CHIPS:
            h = fits.Header(); h["FLATFILE"] = "asFlat-%s-22660002.fits" % c if i < 2 else ""
            flux = truth[c] * 500 * (i + 1)
            if i < 2:
                flux = flux / old[c]       # nightly frame: already flat-fielded
            frames[num][c] = {"flux": flux, "mask": np.zeros(shape, np.uint32), "header": h}

    class _Flat:
        def __init__(self, flat): self.flat = flat
    monkeypatch.setattr(F.dm, "read_files", lambda kind, path, fields=None: _Flat(old[path[2]]))
    flatsum, masks, header, err = F.stack_flat_frames(_Load(frames, old), [101, 102, 103])
    for ic, c in enumerate(F.CHIPS):
        r = flatsum[:, :, ic] / truth[c]
        assert np.std(r / np.median(r)) < 1e-5
    assert not masks.any()


def test_build_flat_rejects_unknown_combine_before_io():
    with pytest.raises(ValueError, match="combine"):
        F.build_flat([12345678], combine="mean")
