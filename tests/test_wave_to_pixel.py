"""apstar_lsf.wave_to_pixel inverts a chip wavelength solution accurately,
including the first pixels, where the linear baseline it fits is ~0."""

import numpy as np
import pytest

from apogee_drp.utils.apstar_lsf import wave_to_pixel

PIXELS = np.arange(2048.0)

SOLUTIONS = {
    "increasing": 15100.0 + 0.2823 * PIXELS - 3.0e-6 * PIXELS**2,
    "decreasing": 16955.0 - 0.2836 * PIXELS - 3.2e-6 * PIXELS**2 + 1.0e-10 * PIXELS**3,
}


@pytest.mark.parametrize("name", sorted(SOLUTIONS))
def test_wave_to_pixel_recovers_pixels_including_the_chip_edge(name):
    wave = SOLUTIONS[name]
    pixels = np.concatenate([np.arange(0.0, 20.0, 0.25), [500.3, 1024.0, 2040.7]])
    wavelengths = np.interp(pixels, PIXELS, wave)
    result = wave_to_pixel(wavelengths, wave)
    assert np.all(np.isfinite(result))
    # The wavelength grid is smooth, so the spline inverse is far better than
    # 0.01 pixel; the old ratio form was off by several pixels near pixel 0.
    np.testing.assert_allclose(result, pixels, atol=0.01)


def test_wave_to_pixel_outside_the_chip_is_nan():
    wave = SOLUTIONS["increasing"]
    result = wave_to_pixel([wave[0] - 1.0, wave[-1] + 1.0], wave)
    assert np.all(np.isnan(result))
