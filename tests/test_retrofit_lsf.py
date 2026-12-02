import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, median_filter

from apogee_drp.utils.retrofit_lsf import reconstruct_weights, visit_shifts, visit_url


def test_visit_shifts_from_dr17_header():
    h = fits.Header()
    h["NVISITS"] = 3
    h["VRAD1"], h["BC1"] = -39.7, 6.3
    h["VREL2"] = 12.0
    h["VRAD3"] = "NaN"
    v = visit_shifts(h)
    assert np.isclose(v[0], -39.7)  # DR17 VRADn is the Doppler shift
    assert v[1] == 12.0
    assert np.isnan(v[2])


def test_reconstruct_weights_recovers_normalized_errors():
    rng = np.random.default_rng(1)
    nwave, nvisit = 3000, 2
    cont = np.vstack([gaussian_filter(1000 + 200 * np.sin(np.arange(nwave) / 700.0 + k), 5) for k in range(nvisit)])
    norm_err = np.vstack([np.full(nwave, 0.01), np.full(nwave, 0.02)])
    norm_err[:, :100] = 0.0  # uncovered
    flux = np.zeros((nvisit + 2, nwave))
    err = np.zeros_like(flux)
    flux[2:] = cont * (1 + 0.001 * rng.standard_normal((nvisit, nwave)))
    flux[2:, :100] = 0.0
    err[2:] = norm_err * cont
    mask = np.zeros(flux.shape, np.int64)
    pixel, glob = reconstruct_weights(flux, err, mask)
    assert pixel.shape == (nvisit, nwave) and glob.shape == (nvisit, nwave)
    assert np.all(pixel[:, :100] == 0) and np.all(glob[:, :100] == 0)
    mid = slice(800, 2200)
    ratio = pixel[0, mid] / pixel[1, mid]
    assert np.allclose(ratio, 4.0, rtol=0.02)
    assert np.allclose(pixel[0, mid], 1e4, rtol=0.05)


def test_visit_url():
    h = fits.Header()
    h["FIELD"] = "116+00"
    url = visit_url(h, "apVisit-dr17-7543-56938-082.fits", telescope="apo25m")
    assert url.endswith("dr17/visit/apo25m/116+00/7543/56938/apVisit-dr17-7543-56938-082.fits")
