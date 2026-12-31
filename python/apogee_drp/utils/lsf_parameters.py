"""Lightweight APOGEE/Doppler packed-LSF format adapter.

The layout follows Doppler's unpack_ghlsf_params/repack_ghlsf_params, originally
based on the APOGEE IDL routines. This adapter requires only NumPy and SciPy; importing a
spectral fitting package and loading its model libraries is unnecessary for I/O.
"""

import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr

# Wing profile types of the packed format (IDL profwingsbin, Doppler
# ghwingsbin). Both are unit-area profiles with parameters (fraction, width).
GAUSSIAN_WING = 1
LORENTZIAN_WING = 2
WING_TYPES = {GAUSSIAN_WING: "gaussian", LORENTZIAN_WING: "lorentzian"}


def check_wing_type(wing_type):
    """A supported wing profile type as int: 1 Gaussian (width = sigma),
    2 Lorentzian (width = half width at half maximum)."""
    t = int(wing_type)
    if t != wing_type or t not in WING_TYPES:
        raise NotImplementedError(
            f"Wing profile type {wing_type} is not supported (1 Gaussian, 2 Lorentzian)"
        )
    return t


def wing_cdf_pdf(z, wing_type):
    """Cumulative distribution and density of the unit-width wing profile.

    ``z`` is (x - center) / width. The pixel-integrated wing between edges
    ``l`` and ``r`` (standardized) is ``cdf(r) - cdf(l)``; its derivatives are
    ``(pdf(l) - pdf(r)) / width`` with respect to the center and
    ``(l pdf(l) - r pdf(r)) / width`` with respect to the width, for either
    type. The Lorentzian falls as 1/(pi z^2) far from the line, the
    grating-scatter wing measured on bright arc lines.
    """
    t = check_wing_type(wing_type)
    z = np.asarray(z, float)
    if t == GAUSSIAN_WING:
        return ndtr(z), np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return 0.5 + np.arctan(z) / np.pi, 1.0 / (np.pi * (1.0 + z * z))


def integrated_wing(offset, width, wing_type, binsize=1.0):
    """Unit-area wing integrated over pixels of size ``binsize`` centred at
    ``offset`` from the line (same units as ``width``)."""
    offset, width = np.broadcast_arrays(np.asarray(offset, float), np.asarray(width, float))
    lo = (offset - 0.5 * binsize) / width
    hi = (offset + 0.5 * binsize) / width
    return wing_cdf_pdf(hi, wing_type)[0] - wing_cdf_pdf(lo, wing_type)[0]


def unpack_parameters(values):
    """Unpack one fiber's Gauss-Hermite LSF parameter vector into a dict.

    The packed layout (apLSF files, ``LSFPARS``; Doppler
    ``unpack_ghlsf_params``) is: binsize, Xoffset, Horder, Porder[Horder+1],
    the polynomial coefficients of each GH term (Porder[i]+1 each),
    Wproftype, nWpar, WPorder[nWpar], and the wing coefficients.  Zero
    padding at the end is allowed.

    Parameters
    ----------
    values : array-like, shape (n,)
        Packed vector, all finite.

    Returns
    -------
    params : dict
        ``binsize`` (pixel binning), ``Xoffset`` (pixel offset of the
        polynomials), ``Horder`` (highest Hermite order), ``Porder``
        (polynomial order of each GH term; term 0 is sigma),
        ``GHcoefs`` (array (Horder+1, max order+1), constant first),
        ``Wproftype``, ``nWpar``, ``WPorder`` and ``Wcoefs`` (same for the
        wings).

    Raises
    ------
    ValueError
        If the vector is not 1-D finite, is truncated, has invalid
        counts or orders, no wing parameters, or nonzero trailing values.
    """
    a = np.asarray(values, float)
    if a.ndim != 1 or len(a) < 6 or not np.isfinite(a).all():
        raise ValueError("Expected a finite one-dimensional packed LSF array")
    position = 0

    def take(n):
        """Next ``n`` values of the packed array."""
        nonlocal position
        if position + n > len(a):
            raise ValueError("Truncated packed LSF array")
        value = a[position : position + n]
        position += n
        return value

    def integers(n):
        """Next ``n`` values as non-negative integer counts or orders."""
        x = take(n)
        if np.any(x != np.floor(x)) or np.any(x < 0) or np.any(x > 100):
            raise ValueError("Invalid packed LSF count or polynomial order")
        return x.astype(int)

    binsize, offset = take(2)
    order = int(integers(1)[0])
    porder = integers(order + 1)

    def coefficients(orders):
        """Next polynomial coefficients for each order, as a zero-padded [term,
        order] array.
        """
        result = np.zeros((len(orders), max(orders) + 1))
        for i, p in enumerate(orders):
            result[i, : p + 1] = take(p + 1)
        return result

    gh = coefficients(porder)
    wtype, nwing = integers(2)
    if nwing < 1:
        raise ValueError("Wing parameters are required by this format adapter")
    wporder = integers(nwing)
    wings = coefficients(wporder)
    # Some files pad the packed vector with zeros.
    if np.any(a[position:] != 0):
        raise ValueError("Unexpected trailing packed LSF parameters")
    return dict(
        binsize=binsize,
        Xoffset=offset,
        Horder=order,
        Porder=porder,
        GHcoefs=gh,
        Wproftype=int(wtype),
        nWpar=int(nwing),
        WPorder=wporder,
        Wcoefs=wings,
    )


def pack_parameters(p):
    """Pack an LSF parameter dict into the flat vector layout.

    The inverse of :func:`unpack_parameters`; the result is checked by
    unpacking it again.

    Parameters
    ----------
    p : dict
        Keys as returned by :func:`unpack_parameters`.

    Returns
    -------
    values : ndarray of float

    Raises
    ------
    ValueError
        If the packed result is invalid.

    Examples
    --------
    >>> v = [1, 0, 0, 1, 1.0, 0.001, 0, 1, 0, 0.0]
    >>> p = unpack_parameters(v)
    >>> p["Porder"], p["GHcoefs"]
    (array([1]), array([[1.   , 0.001]]))
    >>> pack_parameters(p).tolist() == v
    True
    """
    values = [p["binsize"], p["Xoffset"], p["Horder"], *p["Porder"]]
    for row, order in zip(p["GHcoefs"], p["Porder"]):
        values.extend(row[: order + 1])
    values.extend([p["Wproftype"], p["nWpar"], *p["WPorder"]])
    for row, order in zip(p["Wcoefs"], p["WPorder"]):
        values.extend(row[: order + 1])
    result = np.asarray(values, float)
    unpack_parameters(result)
    return result


def _bounded_width(u, width, on, floor, ceiling, degree, iterations=12):
    """Polynomial closest to a width on the chip, bounded outside it.

    Fits the relative difference from ``width`` on the chip, with the
    polynomial held between ``floor`` and ``ceiling`` outside it.  Each pass is
    a least-squares fit, solved as a least-distance problem with non-negative
    least squares (Lawson & Hanson 1974, chapter 23), which any SciPy version
    has.  The passes put more weight where the difference is largest (Lawson's
    algorithm), which brings its maximum close to the smallest possible.

    Parameters
    ----------
    u : ndarray, shape (n,)
        Sample positions, scaled so that the chip is -1..1.
    width : ndarray, shape (n,)
        Width to follow, in pixels; only the on-chip samples are used.
    on : ndarray of bool, shape (n,)
        True for the on-chip samples.
    floor, ceiling : float
        Smallest and largest width allowed outside the chip, in pixels.
    degree : int
        Degree of the polynomial.
    iterations : int, optional
        Number of reweighted passes.  Default 12.

    Returns
    -------
    coefficients : ndarray, shape (degree + 1,), or None
        Power-series coefficients in ``u``, or None if no polynomial of
        this degree satisfies the bounds.
    """
    # Chebyshev basis over the whole range, for conditioning
    reach = np.max(np.abs(u))
    basis = np.polynomial.chebyshev.chebvander(u / reach, degree)
    model = basis[on] / width[on, None]
    outside = basis[~on]
    bounds = np.vstack([outside, -outside])
    limits = np.concatenate([np.full(len(outside), floor), np.full(len(outside), -ceiling)])
    goal = np.zeros(degree + 2)
    goal[-1] = 1.0
    weight = np.ones(on.sum())
    best = None
    for _ in range(iterations):
        # Minimize |A c - b| with G c >= h.  With z = R c - Q'b this is the
        # shortest z with (G R^-1) z >= h - G R^-1 Q'b.
        root = np.sqrt(weight)
        q, r = np.linalg.qr(model * root[:, None])
        target = q.T @ root
        g = np.linalg.solve(r.T, bounds.T).T
        dual = np.vstack([g.T, limits - g @ target])
        try:
            solution, distance = nnls(dual, goal)
        except RuntimeError:  # no convergence
            break
        if distance < 1e-10:  # the bounds are incompatible
            break
        residual = dual @ solution - goal
        coefficients = np.linalg.solve(r, target - residual[:-1] / residual[-1])
        difference = np.abs(model @ coefficients - 1.0)
        if best is None or difference.max() < best[0]:
            best = (difference.max(), coefficients)
        # A small minimum weight keeps every pixel in the fit.
        weight = weight * difference
        if not weight.max() > 0:
            break
        weight = np.maximum(weight / weight.max(), 1e-8)
    if best is None:
        return None
    scaled = np.polynomial.chebyshev.cheb2poly(best[1])
    return scaled / reach ** np.arange(len(scaled))


def keep_widths_positive(p, npix, margin=0.3, floor_fraction=0.25, samples=257):
    """Keep the packed core and wing widths positive just outside the chip.

    Doppler evaluates the LSF a little beyond each end of a chip (it pads the
    model by 25% of the chip), using the packed polynomials there unchanged.
    A width polynomial fitted only on the chip, or across all three chips,
    can cross zero in that region; Doppler's kernel is then NaN there and the
    convolved model is NaN on the whole chip.

    The core sigma (GH term 0) and the wing sigma (wing parameter 1) are
    checked on the chip extended by ``margin`` of its length at each end. A
    polynomial that is already positive there, at least ``floor_fraction`` of
    its smallest on-chip value, is left exactly as it is. Otherwise it is
    refitted, at an order up to 7, to follow its own values on the
    chip as closely as possible while staying above that floor (and below twice
    its largest on-chip value) outside it.

    Parameters
    ----------
    p : dict
        Unpacked parameters (:func:`unpack_parameters`).
    npix : int
        Pixels in the chip, in the packed X coordinate; Doppler evaluates
        the polynomials at ``pixel + Xoffset`` for pixel 0..npix-1.
    margin : float, optional
        Extension at each end, as a fraction of npix.
    floor_fraction : float, optional
        Smallest allowed width outside the chip, as a fraction of the
        smallest on-chip width.
    samples : int, optional
        On-chip sample count; the margins are sampled at the same spacing.

    Returns
    -------
    p : dict
        The parameters, a copy with refitted rows if any changed.
    change : float
        Largest relative change of a refitted width on the chip (0 if none).

    Raises
    ------
    ValueError
        If a width is non-positive on the chip itself, or no refit up to
        order 7 keeps it positive outside.
    """
    offset = float(p["Xoffset"])
    n = float(npix)
    inside = np.linspace(0.0, n - 1, samples)
    step = inside[1] - inside[0]
    # The margins include their outer ends, where a width is most extreme.
    outer = max(int(np.ceil(margin * n / step)), 2)
    left = np.linspace(-margin * n, -step, outer)
    right = np.linspace(n - 1 + step, (1 + margin) * n, outer)
    x = np.concatenate([left, inside, right])
    on = np.zeros(len(x), bool)
    on[len(left) : len(left) + samples] = True
    centre, half = (n - 1) / 2, max((n - 1) / 2, 1.0)
    u = (x - centre) / half
    out = None
    change = 0.0
    for key, row in (("GHcoefs", 0), ("Wcoefs", 1)):
        if p[key].shape[0] <= row:
            continue
        coefficients = p[key][row]
        width = np.polynomial.polynomial.polyval(x + offset, coefficients)
        if not np.all(width[on] > 0):
            raise ValueError(f"Packed LSF {key}[{row}] width is non-positive on the chip")
        floor = floor_fraction * width[on].min()
        if width.min() > floor:
            continue
        # Bounds slightly inside the limits, so that they also hold between the
        # samples.  Orders above 7 would lose accuracy if the coefficients were
        # ever stored in single precision.
        order = max(int(np.flatnonzero(coefficients)[-1]) if np.any(coefficients) else 0, 1)
        fitted = None
        for degree in range(order, 8):
            fit_u = _bounded_width(u, width, on, 1.1 * floor, 2 * width[on].max(), degree)
            if fit_u is None:
                continue
            trial = np.polynomial.polynomial.polyval(u, fit_u)
            if trial.min() <= floor:
                continue
            error = float(np.max(np.abs(trial[on] - width[on]) / width[on]))
            if fitted is None or error < fitted[0]:
                fitted = (error, degree, fit_u, trial)
        if fitted is None:
            raise ValueError(f"Cannot keep packed LSF {key}[{row}] width positive off the chip")
        error, degree, fit_u, trial = fitted
        # Re-express in the packed coordinate X = pixel + Xoffset.
        to_u = np.polynomial.Polynomial([-(offset + centre) / half, 1.0 / half])
        power = np.polynomial.Polynomial(fit_u)(to_u).coef
        if out is None:
            out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        size = max(out[key].shape[1], len(power))
        grown = np.zeros((out[key].shape[0], size))
        grown[:, : out[key].shape[1]] = out[key]
        grown[row] = 0.0
        grown[row, : len(power)] = power
        out[key] = grown
        orders = "Porder" if key == "GHcoefs" else "WPorder"
        out[orders] = np.array(out[orders], int)
        out[orders][row] = len(power) - 1
        change = max(change, float(np.max(np.abs(trial[on] - width[on]) / width[on])))
    return (p if out is None else out), change
