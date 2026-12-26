"""
Tests for the spectroperfectionism prototype (apred/specperfect.py).

They check:
  1. PSF footprints integrate to 1;
  2. R rows sum to 1, and the decorrelated covariance is diagonal;
  3. the patch extractor with a global solve matches the exact dense B&S answer;
  4. extracted fluxes minus R·truth are consistent with the errors (pulls ~ N(0,1));
  5. a half-pixel dither pair on a half-pixel grid is solvable and its errors are right;
  6. the R bug in the 2023 prismatic code (column instead of row normalisation) stays fixed.
"""

import numpy as np
import pytest

from apogee_drp.apred import specperfect as sp


def _frame(nfib=5, nx=100, seed=1, fluxes=(2000, 20000, 200, 5000, 500)):
    """ A small multi-fiber frame with a tilted PSF, curved traces and absorption lines. """
    cols = np.arange(nx)
    ny = int(6.8*nfib) + 12
    ytrace = np.array([6 + 6.8*k + 1e-4*(cols - nx/2)**2 + 0.01*cols for k in range(nfib)])
    psf = sp.TiltedGaussianPSF(1.21, 0.90, 0.24, osamp=4)
    lines = 1 - 0.6*np.exp(-0.5*((cols[None, :] - np.array([25, 51, 77])[:, None])/1.0)**2).sum(0)
    ftrue = np.array([lines*a for a in fluxes[:nfib]])
    return (ny, nx), ytrace, psf, ftrue, np.random.default_rng(seed)


def test_footprint_normalised():
    psf = sp.TiltedGaussianPSF(1.21, 0.90, 0.24, osamp=8)
    xc = np.array([10.0, 10.3, 10.5]); yc = np.array([8.0, 8.25, 8.5])
    _, _, vals = psf.footprint(np.zeros(3, int), xc, yc, hx=7, hy=7)
    assert np.allclose(vals.sum(axis=(1, 2)), 1.0, atol=1e-4)


def test_global_matches_dense_and_r_rows_sum_to_one():
    shape, ytrace, psf, ftrue, rng = _frame()
    nfib, nx = ftrue.shape
    xsamp = np.arange(nx, dtype=float)
    im, iv, _ = sp.simulate(shape, xsamp, ytrace, psf, ftrue, rng=rng)
    out = sp.extract(im, iv, xsamp, ytrace, psf, nfcore=2, nwcore=32)
    fr, ivr, R = sp.dense_reference(out['M'], out['b'], nfib, nx)
    # Patch R + global f reproduce the dense answer
    assert np.max(np.abs(out['flux'] - fr)*np.sqrt(ivr)) < 0.02
    assert np.allclose(out['ivar'], ivr, rtol=1e-5)
    # R rows sum to 1; the stored band holds almost all of each row
    assert np.allclose(R.sum(axis=1), 1.0)
    assert np.max(np.abs(out['rlost'])) < 1e-3
    # The decorrelated covariance R C Rᵀ is diagonal within each fiber
    C = np.linalg.inv(out['M'].toarray() + 1e-8*np.mean(out['M'].diagonal())*np.eye(nfib*nx))
    s = slice(0, nx)
    C2 = R[s, s] @ C[s, s] @ R[s, s].T
    off = C2 - np.diag(np.diag(C2))
    assert np.max(np.abs(off))/np.max(np.diag(C2)) < 1e-6


def test_pulls_against_truth():
    shape, ytrace, psf, ftrue, rng = _frame(seed=7)
    nfib, nx = ftrue.shape
    xsamp = np.arange(nx, dtype=float)
    im, iv, _ = sp.simulate(shape, xsamp, ytrace, psf, ftrue, rng=rng)
    out = sp.extract(im, iv, xsamp, ytrace, psf, nfcore=2, nwcore=32)
    _, ivr, R = sp.dense_reference(out['M'], out['b'], nfib, nx)
    Rf = (R @ ftrue.ravel()).reshape(nfib, nx)
    pull = ((out['flux'] - Rf)*np.sqrt(out['ivar']))[:, 8:-8]
    assert abs(pull.mean()) < 0.15
    assert 0.85 < pull.std() < 1.15


def test_dither_pair_half_pixel_grid():
    shape, ytrace, psf, ftrue, rng = _frame(nfib=3, nx=80, seed=11)
    nfib, nx = ftrue.shape
    xsamp = np.arange(0, nx, 0.5)
    fhalf = np.repeat(ftrue, 2, axis=1)/2      # flux per half-pixel sample
    ims, ivs = [], []
    for xo in (0.0, 0.5):
        im, iv, _ = sp.simulate(shape, xsamp, ytrace, psf, fhalf, xoffset=xo, rng=rng)
        ims.append(im); ivs.append(iv)
    out = sp.extract(ims, ivs, xsamp, ytrace, psf, xoffsets=[0.0, 0.5], nfcore=1, nwcore=48, wpad=16,
                     ndiag=15)
    assert np.all(np.isfinite(out['flux'])) and np.all(out['ivar'] > 0)
    _, _, R = sp.dense_reference(out['M'], out['b'], nfib, len(xsamp))
    Rf = (R @ fhalf.ravel()).reshape(nfib, len(xsamp))
    pull = ((out['flux'] - Rf)*np.sqrt(out['ivar']))[:, 20:-20]
    assert 0.8 < pull.std() < 1.2


def test_prismatic_r_normalisation_bug_is_fixed():
    # Q * (1/s) (the 2023 code) normalises columns; B&S need rows.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 30)); Cinv = X @ X.T + 30*np.eye(30)
    R, _ = sp._decorrelate_fiber_block(np.linalg.inv(Cinv))
    assert np.allclose(R.sum(axis=1), 1.0)
