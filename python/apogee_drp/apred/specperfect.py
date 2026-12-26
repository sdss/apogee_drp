"""
Spectroperfectionism extraction (Bolton & Schlegel 2010, PASP 122, 248) for APOGEE frames.

PROTOTYPE, not used by the pipeline. See docs/design/spectroperfectionism.md.

The 2D image is modelled as p = A f + noise:
  - p is the image, flattened (one or more exposures, stacked);
  - f holds the unknown fluxes: one value per (fiber, wavelength sample);
  - column u of A is the pixel-integrated 2D PSF of unknown u, at its trace position.

Step by step:
  1. Build A as a sparse matrix (`build_A`). Each unknown touches only a small footprint
     of pixels (±hx columns, ±hy rows), so A has about (2hx+1)(2hy+1) entries per column.
     A dither pair is handled by building one A per exposure, with the exposure's x offset,
     and stacking them.
  2. Form the normal equations M = Aᵀ N⁻¹ A and b = Aᵀ N⁻¹ p (`normal_equations`).
     M is the inverse covariance of the deconvolved fluxes f. It is sparse and nearly
     banded: an unknown couples only to nearby wavelengths in its own fiber and the two
     neighbouring fibers.
  3. Solve M f = b for the deconvolved fluxes over the whole frame at once, so there are
     no patch seams (`solve_pcg`: conjugate gradients preconditioned by an exact banded
     Cholesky of each fiber's block; `solve_global`: sparse LU, slower at chip scale). f itself is very noisy
     (deconvolution), and is never the product.
  4. Compute the resolution matrix in overlapping patches (`resolution_patches`). It uses
     the "signal" decorrelation of B&S eq. 17-19, as DESI does:
       C   = M⁻¹ inside a padded patch (approximates the global covariance near the core);
       Q_k = (C_kk)^(-1/2) for each fiber's own diagonal block;
       s   = Q_k summed along rows;   R_k = Q_k / s (row-normalised);   ivar = s².
     A small ridge keeps M invertible where the data do not constrain f (undersampling,
     masked pixels). ivar is then taken from the true noise covariance
     R (M+λ)⁻¹ M (M+λ)⁻¹ Rᵀ, which equals 1/s² when λ = 0.
     R has no cross-fiber terms, so reconvolving does not put crosstalk back. The price is
     a small correlation of the noise between neighbouring fibers.
  5. The extracted spectrum is flux = R f, with uncorrelated per-pixel errors ivar. R is
     stored as a band of diagonals, as in DESI's Resolution format.

`simulate` builds a frame with the same model, for tests and for the "is it worth it"
study.

Conventions:
  - x is the detector column (dispersion), y the row (spatial).
  - Pixel centres are at integer coordinates.
  - Unknown u = k*nwave + j, for fiber k and wavelength sample j. Sample j sits at
    column xsamp[j]; the trace gives its row, ytrace[k](x).
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import linalg

__all__ = ['TiltedGaussianPSF', 'build_A', 'normal_equations', 'solve_global', 'solve_pcg',
           'resolution_patches', 'extract', 'simulate', 'dense_reference']


class TiltedGaussianPSF:
    """
    A pixel-integrated, rotated 2D Gaussian PSF.

    Parameters
    ----------
    sigma1, sigma2 : float or array
       Gaussian sigmas along the two principal axes (pixels).
    theta : float or array
       Rotation angle (radians), in the same convention as prismatic/specperfect.py.
       That is the convention of the 2023 apgtest measurement on LCO chip b
       (sigma1=1.21, sigma2=0.90, theta=0.24).
    osamp : int
       Sub-pixel sampling per axis for the pixel integration.

    Any parameter can be an array with one value per unknown, for a PSF that varies
    across the detector. A callable taking (fiber, x) arrays is also accepted.
    """

    def __init__(self, sigma1, sigma2, theta, osamp=4):
        self.sigma1, self.sigma2, self.theta = sigma1, sigma2, theta
        self.osamp = osamp

    def _par(self, p, fib, x):
        """ Evaluate parameter p (constant, per-unknown array or callable). """
        if callable(p):
            return np.asarray(p(fib, x), float)
        return np.broadcast_to(np.asarray(p, float), x.shape)

    def precision(self, fib, x):
        """ Return the precision-matrix terms (a, b, c): exponent -0.5*(a dx² + b dx dy + c dy²). """
        s1 = self._par(self.sigma1, fib, x)
        s2 = self._par(self.sigma2, fib, x)
        th = self._par(self.theta, fib, x)
        c2, s2t, sn2 = np.cos(th)**2, np.sin(2*th), np.sin(th)**2
        a = c2/s1**2 + sn2/s2**2
        b = s2t/s1**2 - s2t/s2**2
        c = sn2/s1**2 + c2/s2**2
        norm = 1.0/(2*np.pi*s1*s2)       # integral over the plane is 1
        return a, b, c, norm

    def footprint(self, fib, xc, yc, hx, hy):
        """
        Pixel-integrated PSF values on a (2hy+1, 2hx+1) footprint around each unknown.

        Returns
        -------
        ix0, iy0 : int arrays [U]
           Lower-left pixel of each footprint.
        vals : float array [U, 2hy+1, 2hx+1]
        """
        os_ = self.osamp
        ix0 = np.round(xc).astype(int) - hx
        iy0 = np.round(yc).astype(int) - hy
        d = (np.arange(os_) + 0.5)/os_ - 0.5                    # sub-pixel offsets
        px = np.arange(2*hx+1)
        py = np.arange(2*hy+1)
        # dx[U, nx, os], dy[U, ny, os]: sub-sample position minus PSF centre
        dx = (ix0[:, None, None] + px[None, :, None] + d[None, None, :]) - xc[:, None, None]
        dy = (iy0[:, None, None] + py[None, :, None] + d[None, None, :]) - yc[:, None, None]
        a, b, c, norm = self.precision(fib, xc)
        a = a[:, None, None, None, None]
        b = b[:, None, None, None, None]
        c = c[:, None, None, None, None]
        DX = dx[:, None, None, :, :]                             # [U,1,1,nx,os]
        DY = dy[:, :, :, None, None]                             # [U,ny,os,1,1]
        g = np.exp(-0.5*(a*DX**2 + b*DX*DY + c*DY**2))           # [U,ny,os,nx,os]
        vals = g.sum(axis=(2, 4)) * (norm/os_**2)[:, None, None]
        return ix0, iy0, vals


def build_A(shape, xsamp, ytrace, psf, hx=5, hy=4, xoffset=0.0, chunk=20000):
    """
    Build the sparse projection matrix A [npix, nfib*nwave] for one exposure.

    Parameters
    ----------
    shape : (ny, nx)
       Image shape.
    xsamp : array [nwave]
       Columns of the wavelength samples (the unknowns' x positions).
    ytrace : array [nfib, nx]
       Trace row of each fiber at each column.
    psf : TiltedGaussianPSF (or anything with the same footprint method).
    hx, hy : int
       Footprint half-widths in pixels.
    xoffset : float
       Shift of this exposure in x (the dither offset), in pixels.

    Footprint pixels that fall off the image are dropped.
    """
    ny, nx = shape
    nwave = len(xsamp)
    ytrace = np.atleast_2d(np.asarray(ytrace, float))
    nfib = ytrace.shape[0]
    cols = np.arange(nx)
    # Unknown positions: x = xsamp + offset, y = trace interpolated at that column
    fib = np.repeat(np.arange(nfib), nwave)
    xc = np.tile(np.asarray(xsamp, float), nfib) + xoffset
    yc = np.concatenate([np.interp(xsamp + xoffset, cols, ytrace[k]) for k in range(nfib)])
    rows_all, cols_all, vals_all = [], [], []
    for u0 in range(0, nfib*nwave, chunk):
        sl = slice(u0, min(u0+chunk, nfib*nwave))
        ix0, iy0, vals = psf.footprint(fib[sl], xc[sl], yc[sl], hx, hy)
        U = vals.shape[0]
        IX = ix0[:, None, None] + np.arange(2*hx+1)[None, None, :]
        IY = iy0[:, None, None] + np.arange(2*hy+1)[None, :, None]
        IX, IY = np.broadcast_to(IX, vals.shape), np.broadcast_to(IY, vals.shape)
        good = (IX >= 0) & (IX < nx) & (IY >= 0) & (IY < ny)
        uu = np.broadcast_to((np.arange(U) + u0)[:, None, None], vals.shape)
        rows_all.append((IY*nx + IX)[good])
        cols_all.append(uu[good])
        vals_all.append(vals[good])
    A = sp.csr_matrix((np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
                      shape=(ny*nx, nfib*nwave))
    return A


def normal_equations(As, images, ivars):
    """
    M = Σ_e A_eᵀ N_e⁻¹ A_e and b = Σ_e A_eᵀ N_e⁻¹ p_e over exposures e.

    Masked pixels should have ivar = 0.
    """
    M, b = None, None
    for A, im, iv in zip(As, images, ivars):
        W = sp.diags(np.asarray(iv, float).ravel())
        AtW = (A.T @ W).tocsr()
        Me = (AtW @ A).tocsr()
        be = AtW @ np.asarray(im, float).ravel()
        M = Me if M is None else M + Me
        b = be if b is None else b + be
    return M.tocsc(), b


def _ridge(M, ridge):
    """ Add ridge*(mean diagonal) to the diagonal. This regularises unknowns with no data. """
    if ridge <= 0:
        return M
    d = M.diagonal()
    lev = ridge*np.mean(d[d > 0]) if np.any(d > 0) else ridge
    return (M + sp.diags(np.full(M.shape[0], lev))).tocsc()


def solve_global(M, b, ridge=1e-8):
    """ Solve M f = b for the deconvolved fluxes, with a sparse LU factorisation. """
    lu = spla.splu(_ridge(M, ridge), permc_spec='COLAMD')
    return lu.solve(b)


def solve_pcg(M, b, nfib, nwave, ridge=1e-8, rtol=1e-10, maxiter=200):
    """
    Solve M f = b by conjugate gradients, preconditioned with each fiber's own block.

    Within a fiber, M is banded in wavelength and badly conditioned (deconvolution), so
    each fiber block is solved exactly with a banded Cholesky. Fibers couple only through
    the PSF wings, which is weak, so CG needs few iterations.

    Returns f and the number of iterations.
    """
    Mr = _ridge(M, ridge).tocsr()
    chol = []
    for k in range(nfib):
        s = slice(k*nwave, (k+1)*nwave)
        Mkk = Mr[s, s].tocoo()
        u = int(np.max(np.abs(Mkk.row - Mkk.col))) if Mkk.nnz else 0
        ab = np.zeros((u+1, nwave))
        Mkk = Mkk.tocsr()
        for d in range(u+1):
            ab[u-d, d:] = Mkk.diagonal(d)
        chol.append(linalg.cholesky_banded(ab, lower=False))

    def prec(r):
        r = np.asarray(r).reshape(nfib, nwave)
        return np.concatenate([linalg.cho_solve_banded((chol[k], False), r[k]) for k in range(nfib)])

    P = spla.LinearOperator(Mr.shape, matvec=prec, dtype=float)
    niter = [0]

    def cb(xk):
        niter[0] += 1
    try:
        f, info = spla.cg(Mr, b, M=P, rtol=rtol, atol=0.0, maxiter=maxiter, callback=cb)
    except TypeError:    # scipy < 1.12 uses tol
        f, info = spla.cg(Mr, b, M=P, tol=rtol, atol=0.0, maxiter=maxiter, callback=cb)
    if info != 0:
        raise RuntimeError('specperfect.solve_pcg did not converge (info=%d)' % info)
    return f, niter[0]


def _decorrelate_fiber_block(Ckk):
    """ Q = C_kk^(-1/2); returns R (row-normalised Q) and ivar = s². """
    w, v = linalg.eigh(0.5*(Ckk + Ckk.T))
    w = np.clip(w, w.max()*1e-14, None)
    Q = (v / np.sqrt(w)) @ v.T
    s = Q.sum(axis=1)
    return Q/s[:, None], s**2


def resolution_patches(M, b, nfib, nwave, nfcore=5, nwcore=64, fpad=1, wpad=12,
                       ndiag=11, ridge=1e-8, f=None):
    """
    Resolution matrix, decorrelated fluxes and their ivar, computed patch by patch.

    For each patch of nfcore fibers × nwcore wavelengths, padded by fpad fibers and wpad
    wavelengths on each side:
      a. take the dense patch block of M (with ridge) and invert it to get C;
      b. for each core fiber, decorrelate its own diagonal block of C (B&S eq. 17-19);
      c. keep the core wavelengths' rows of R, and apply them to f.

    If f is None, f is solved inside each patch from b (DESI-style). Otherwise the global
    f is used.

    Returns
    -------
    flux, ivar : [nfib, nwave]
    rdiag : [nfib, ndiag, nwave]
       Band of R around the diagonal: rdiag[k, d, j] = R[j, j + d - ndiag//2].
    rlost : [nfib, nwave]
       Fraction of each R row outside the stored band.
    maxcorr : [nfib, nwave]
       Largest correlation of each output pixel's noise with another pixel of the same
       fiber. It is 0 in exact B&S. A ridge makes it nonzero.
    """
    Mr = _ridge(M, ridge).tocsr()
    M0 = M.tocsr()
    maxcorr = np.zeros((nfib, nwave))
    flux = np.zeros((nfib, nwave))
    ivar = np.zeros((nfib, nwave))
    hw = ndiag//2
    rdiag = np.zeros((nfib, ndiag, nwave))
    rlost = np.zeros((nfib, nwave))
    for k0 in range(0, nfib, nfcore):
        k1 = min(k0+nfcore, nfib)
        pk0, pk1 = max(k0-fpad, 0), min(k1+fpad, nfib)
        for j0 in range(0, nwave, nwcore):
            j1 = min(j0+nwcore, nwave)
            pj0, pj1 = max(j0-wpad, 0), min(j1+wpad, nwave)
            npw = pj1 - pj0
            idx = (np.arange(pk0, pk1)[:, None]*nwave + np.arange(pj0, pj1)[None, :]).ravel()
            # a. Dense patch block. Only the core fibers' columns of C = Mp⁻¹ are needed,
            #    so factor once (Cholesky) and solve for those columns.
            Mp = Mr[idx][:, idx].toarray()
            ocore = (np.arange(k0, k1) - pk0)*npw
            ccols = (ocore[:, None] + np.arange(npw)[None, :]).ravel()
            try:
                cf = linalg.cho_factor(Mp, lower=False, check_finite=False)
                E = np.zeros((len(idx), len(ccols)))
                E[ccols, np.arange(len(ccols))] = 1.0
                Ccols = linalg.cho_solve(cf, E, check_finite=False)       # [npatch, ncore*npw]
                fp = linalg.cho_solve(cf, b[idx], check_finite=False) if f is None else f[idx]
            except linalg.LinAlgError:
                w, v = linalg.eigh(0.5*(Mp + Mp.T))
                w = np.clip(w, w.max()*1e-14, None)
                C = (v / w) @ v.T
                Ccols = C[:, ccols]
                fp = C @ b[idx] if f is None else f[idx]
            # The ridge makes C = (M+λ)⁻¹ overstate the noise in modes the data do not
            # constrain (undersampling). The true covariance of f is the sandwich C M C.
            Mp0 = M0[idx][:, idx].toarray()
            for ic, k in enumerate(range(k0, k1)):
                # b. Decorrelate this fiber's own block
                o = ocore[ic]
                Ck = Ccols[:, ic*npw:(ic+1)*npw]                        # C[:, fiber k]
                R, iv = _decorrelate_fiber_block(Ck[o:o+npw])
                Ctrue_kk = Ck.T @ (Mp0 @ Ck)
                # c. Keep the core rows. ivar comes from the true covariance R Ctrue Rᵀ;
                #    without a ridge it equals s² (B&S eq. 13).
                core = np.arange(j0, j1) - pj0
                flux[k, j0:j1] = R[core] @ fp[o:o+npw]
                Rc = R[core]
                cov = Rc @ Ctrue_kk @ Rc.T
                dg = np.diag(cov)
                ivar[k, j0:j1] = 1/dg
                if len(dg) > 1:
                    rho = np.abs(cov - np.diag(dg))/np.sqrt(np.outer(dg, dg))
                    maxcorr[k, j0:j1] = rho.max(axis=1)
                for d in range(-hw, hw+1):
                    cc = core + d
                    ok = (cc >= 0) & (cc < npw)
                    rdiag[k, d+hw, j0:j1][ok] = R[core[ok], cc[ok]]
                rlost[k, j0:j1] = 1 - rdiag[k, :, j0:j1].sum(axis=0)
    return flux, ivar, rdiag, rlost, maxcorr


def extract(images, ivars, xsamp, ytrace, psf, xoffsets=None, hx=5, hy=4, fmode='pcg',
            ridge=1e-8, verbose=False, **patchkw):
    """
    Run the whole extraction on one or more exposures.

    Parameters
    ----------
    images, ivars : list of 2D arrays (one per exposure), or one 2D array each.
    xsamp : array [nwave]
       Columns of the output wavelength samples. With a dither pair this can be a
       half-pixel grid.
    ytrace : array [nfib, nx]
    psf : TiltedGaussianPSF
    xoffsets : list of float, optional
       x offset of each exposure (dither); default 0 for all.
    fmode : 'pcg', 'global' or 'patch'
       Solve f over the whole frame by preconditioned CG (default) or sparse LU, or
       inside each patch as DESI does (inexact at patch edges).

    Returns a dict with flux, ivar, rdiag, rlost, maxcorr, fdeconv, timing, M, b and A.
    """
    if isinstance(images, np.ndarray) and images.ndim == 2:
        images, ivars = [images], [ivars]
    if xoffsets is None:
        xoffsets = [0.0]*len(images)
    nfib, nwave = ytrace.shape[0], len(xsamp)
    t = {}
    t0 = time.time()
    # 1. Projection matrix per exposure
    As = [build_A(im.shape, xsamp, ytrace, psf, hx=hx, hy=hy, xoffset=xo) for im, xo in zip(images, xoffsets)]
    t['build_A'] = time.time() - t0
    t0 = time.time()
    # 2. Normal equations
    M, b = normal_equations(As, images, ivars)
    t['normal'] = time.time() - t0
    t0 = time.time()
    # 3. Deconvolved fluxes
    niter = None
    if fmode == 'pcg':
        f, niter = solve_pcg(M, b, nfib, nwave, ridge=ridge)
    elif fmode == 'global':
        f = solve_global(M, b, ridge=ridge)
    else:
        f = None
    t['solve'] = time.time() - t0
    t0 = time.time()
    # 4-5. Resolution, decorrelated fluxes and ivar
    flux, ivar, rdiag, rlost, maxcorr = resolution_patches(M, b, nfib, nwave, ridge=ridge, f=f, **patchkw)
    t['resolution'] = time.time() - t0
    if verbose:
        print('specperfect timing (s): ' + ', '.join('%s %.2f' % kv for kv in t.items()))
    return dict(flux=flux, ivar=ivar, rdiag=rdiag, rlost=rlost, maxcorr=maxcorr, fdeconv=f, niter=niter, timing=t, M=M, b=b, A=As)


def simulate(shape, xsamp, ytrace, psf, ftrue, xoffset=0.0, readnoise=5.0, gain=1.0,
             rng=None, hx=5, hy=4):
    """
    Simulate one exposure from fluxes ftrue [nfib, nwave] with the same forward model.

    Noise is Poisson (Gaussian approximation) plus read noise. Returns (image, ivar, model).
    ftrue is the flux per wavelength sample, so a finer xsamp grid needs a proportionally
    smaller ftrue for the same total.
    """
    rng = np.random.default_rng(rng)
    A = build_A(shape, xsamp, ytrace, psf, hx=hx, hy=hy, xoffset=xoffset)
    model = (A @ np.asarray(ftrue, float).ravel()).reshape(shape)
    var = np.maximum(model, 0)/gain + readnoise**2
    image = model + rng.normal(size=shape)*np.sqrt(var)
    return image, 1/var, model


def dense_reference(M, b, nfib, nwave, ridge=1e-8):
    """
    Exact dense B&S with signal decorrelation over the whole problem. For tests only.
    Returns flux, ivar and the full R [nfib*nwave, nfib*nwave].
    """
    Md = _ridge(M, ridge).toarray()
    w, v = linalg.eigh(0.5*(Md + Md.T))
    w = np.clip(w, w.max()*1e-14, None)
    C = (v / w) @ v.T
    f = C @ b
    R = np.zeros_like(C)
    ivar = np.zeros(nfib*nwave)
    Ctrue = C @ M.toarray() @ C
    for k in range(nfib):
        s = slice(k*nwave, (k+1)*nwave)
        Rk, _ = _decorrelate_fiber_block(C[s, s])
        R[s, s] = Rk
        ivar[s] = 1/np.diag(Rk @ Ctrue[s, s] @ Rk.T)
    return (R @ f).reshape(nfib, nwave), ivar.reshape(nfib, nwave), R
