"""Measure detector read noise from pairs of dark exposures (IDL ``getrn.pro``)."""

from __future__ import annotations

import numpy as np

from ...utils import numerics


def fowler_sample(cube, nfowler):
    """Turn a ramp into one image of total counts.

    Parameters
    ----------
    cube : array-like, shape (ny, nx, nread)
        The ramp, reads along the last axis.
    nfowler : int
        0: up-the-ramp, the least-squares slope through all reads times
        (nread - 1).  m >= 1: Fowler sampling, the mean of the last m
        reads minus the mean of the first m reads.

    Returns
    -------
    image : ndarray of float, shape (ny, nx)
        Total counts over the ramp.

    Raises
    ------
    ValueError
        If ``cube`` is not 3-D or ``2*nfowler > nread``.

    Examples
    --------
    >>> import numpy as np
    >>> cube = np.broadcast_to(np.arange(10.0), (2, 2, 10))
    >>> fowler_sample(cube, 0)[0, 0], fowler_sample(cube, 2)[0, 0]
    (9.0, 8.0)
    """
    cube = np.asarray(cube, dtype=float)
    if cube.ndim != 3:
        raise ValueError("cube must have shape (ny, nx, nread)")
    nread = cube.shape[-1]
    if nfowler == 0:
        # Equally spaced up-the-ramp least-squares slope, scaled to total counts.
        x = np.arange(nread, dtype=float)
        weights = x - x.mean()
        return np.tensordot(cube, weights, axes=(-1, 0)) / np.sum(
            weights**2
        ) * (nread - 1)
    m = int(nfowler)
    if m < 1 or 2 * m > nread:
        raise ValueError("invalid Fowler sample count")
    return np.mean(cube[..., -m:], axis=-1) - np.mean(cube[..., :m], axis=-1)


def getrn(cubes1, cubes2, *, max_reads=47):
    """Measure the read noise of each chip and readout channel from two darks.

    Python version of IDL ``getrn.pro``.  For each chip, each of 6
    sampling modes (up-the-ramp, then Fowler 1-5) and each of the 4
    readout channels (512 columns, using columns 5-507 of the channel and
    rows 10-2040), it measures:

    - rn1: robust scatter (MAD-based) of the second exposure's image.
    - rn2: robust scatter of the difference of the two images / sqrt(2),
      which removes fixed patterns.  This is the usual read noise.
    - rn1corr, rn2corr: rn1 and rn2 times sqrt(m*n*(n+1) / (12*(n-1))),
      the factor that converts the noise of the sampled image to the
      single-read noise for m samples at each of n points.
    - rn3 (Fowler 1 only): robust scatter of read-to-read differences
      / sqrt(2).

    Parameters
    ----------
    cubes1, cubes2 : sequence of 3 array-like
        Two dark exposures, each chips a, b, c, as ramps of shape
        (ny, nx, nread).
    max_reads : int, optional, keyword-only
        Use only the first ``max_reads`` reads, as IDL does.  Default 47.

    Returns
    -------
    rnlog : structured ndarray, 3 rows (one per chip)
        Fields ``n`` and ``m`` (6,): the sampling points and samples per
        point of each mode; ``rn1``, ``rn1corr``, ``rn2``, ``rn2corr``,
        ``rn3``, ``rn4`` (4, 6): noise in DN per channel and mode.
        ``rn4`` is not filled (0), as in IDL.

    Raises
    ------
    ValueError
        If there are not three chips per exposure or a pair of cubes does
        not have the same 3-D shape.
    """
    if len(cubes1) != 3 or len(cubes2) != 3:
        raise ValueError("cubes1 and cubes2 must each contain three chips")
    dtype = [
        ("n", "i2", (6,)),
        ("m", "i2", (6,)),
        ("rn1", "f4", (4, 6)),
        ("rn1corr", "f4", (4, 6)),
        ("rn2", "f4", (4, 6)),
        ("rn2corr", "f4", (4, 6)),
        ("rn3", "f4", (4, 6)),
        ("rn4", "f4", (4, 6)),
    ]
    result = np.zeros(3, dtype=dtype)

    for ichip, (first, second) in enumerate(zip(cubes1, cubes2)):
        first = np.asarray(first, dtype=float)[..., :max_reads]
        second = np.asarray(second, dtype=float)[..., :max_reads]
        if first.shape != second.shape or first.ndim != 3:
            raise ValueError("paired cubes must have identical 3-D shapes")
        nreads = first.shape[-1]
        for sampling in range(6):
            m = 1 if sampling == 0 else sampling
            n = nreads if sampling == 0 else 2
            result["m"][ichip, sampling] = m
            result["n"][ichip, sampling] = n
            image1 = fowler_sample(first, sampling)
            image2 = fowler_sample(second, sampling)
            correction = np.sqrt(m * n * (n + 1.0) / (12.0 * (n - 1.0)))

            for quadrant in range(4):
                x0 = quadrant * 512 + 5
                x1 = min((quadrant + 1) * 512 - 4, first.shape[1])
                y0, y1 = 10, min(2041, first.shape[0])
                if x0 >= x1 or y0 >= y1:
                    continue
                section2 = image2[y0:y1, x0:x1]
                difference = image1[y0:y1, x0:x1] - section2
                rn1 = numerics.mad(section2)
                rn2 = numerics.mad(difference) / np.sqrt(2.0)
                result["rn1"][ichip, quadrant, sampling] = rn1
                result["rn1corr"][ichip, quadrant, sampling] = rn1 * correction
                result["rn2"][ichip, quadrant, sampling] = rn2
                result["rn2corr"][ichip, quadrant, sampling] = rn2 * correction
                if sampling == 1:
                    reads = first[y0:y1, x0:x1]
                    result["rn3"][ichip, quadrant, sampling] = (
                        numerics.mad(np.diff(reads, axis=-1)) / np.sqrt(2.0)
                    )
    return result


def rnhtml(rn_tables, outfile):
    """Write a web page table of read-noise measurements (IDL ``rnhtml``).

    Parameters
    ----------
    rn_tables : iterable of (str, structured ndarray)
        Pairs of a label (e.g. the exposure pair) and the :func:`getrn`
        result.  One table row per label and chip, with the ``rn2`` value
        of every sampling mode and channel.
    outfile : str or Path
        HTML file to write.  Its directory is created if needed.

    Returns
    -------
    outfile : Path
        The file written.
    """
    from pathlib import Path

    rows = [
        "<html><body>",
        "Readout noise is given in DN (as measured)",
        "<table border='2'><tr><th>File</th><th>Chip</th>",
    ]
    rows.extend(
        f"<th>FS {fs}, Q{quad}</th>"
        for fs in range(6)
        for quad in range(4)
    )
    rows.append("</tr>")
    for name, table in rn_tables:
        for chip in range(3):
            rows.append(f"<tr><td>{name}</td><td>{chip}</td>")
            rows.extend(
                f"<td>{table['rn2'][chip, quad, fs]:.2f}</td>"
                for fs in range(6)
                for quad in range(4)
            )
            rows.append("</tr>")
    rows.append("</table></body></html>")
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text("".join(rows), encoding="utf-8")
    return outfile
