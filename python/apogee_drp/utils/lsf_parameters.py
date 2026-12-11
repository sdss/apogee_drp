"""Lightweight APOGEE/Doppler packed-LSF format adapter.

The layout follows Doppler's unpack_ghlsf_params/repack_ghlsf_params, originally
based on the APOGEE IDL routines. This adapter requires only NumPy; importing a
spectral fitting package and loading its model libraries is unnecessary for I/O.
"""

import numpy as np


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
