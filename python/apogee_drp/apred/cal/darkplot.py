"""Dark-frame diagnostic plots."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def darkplot(dark, mask, darkfile, *, badmask=0):
    """Make the diagnostic plots of a dark calibration (IDL ``darkplot``).

    Writes a 2x2 figure: histograms of the dark counts at the middle
    read and the last read (both minus read 1); the same on log axes; a
    histogram of last/middle for pixels with > 100 counts at the middle
    read (2 for a constant dark current); and the cumulative
    distributions.  Also writes a grayscale image of the full dark,
    clipped to -20..100 counts.

    Parameters
    ----------
    dark : array-like, shape (ny, nx, nread)
        Dark cube with reads on the last axis (``np.moveaxis(dark, 0, -1)``
        of the DARK extension).
    mask : array-like of int, shape (ny, nx)
        Dark MASK.  Pixels with any ``badmask`` bit set are left out of
        the ratio histogram.
    darkfile : str or Path
        Output base name, normally ``plots/<p>Dark-<chip>-<id>``.
    badmask : int, optional, keyword-only
        Mask bits to leave out of the ratio histogram.  Default 0 (none).

    Returns
    -------
    plot_file : Path
        ``<darkfile>.png``, the figure.
    image_file : Path
        ``<darkfile>2.jpg``, the image.

    Raises
    ------
    ValueError
        If ``dark`` is not 3-D or ``mask`` does not match it.
    """
    cube = np.asarray(dark, dtype=float)
    mask = np.asarray(mask)
    if cube.ndim != 3 or mask.shape != cube.shape[:2]:
        raise ValueError("dark must be (ny,nx,nread) and mask must be (ny,nx)")
    nread = cube.shape[-1]
    middle, final = (nread - 1) // 2, nread - 1
    differences = [cube[..., middle] - cube[..., 1],
                   cube[..., final] - cube[..., 1]]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for values in differences:
        values = values[np.isfinite(values)]
        axes[0, 0].hist(values, bins=200, range=(0, 100), histtype="step")
        positive = values[values > 0]
        axes[1, 0].hist(positive, bins=np.logspace(-1, 4, 150),
                        histtype="step")
    axes[0, 0].set(xlabel="total dark", ylabel="N pixels")
    axes[1, 0].set(xscale="log", yscale="log", xlabel="dark rate",
                   ylabel="N pixels")

    d1, d2 = differences[1], differences[0]
    good = (d2 > 100) & ((mask & badmask) == 0) & np.isfinite(d1 / d2)
    axes[0, 1].hist((d1 / d2)[good], bins=40, range=(0, 4))
    axes[0, 1].set(xlabel="full / first-half dark")
    for values in differences:
        values = values[np.isfinite(values)]
        axes[1, 1].hist(values, bins=200, range=(0, 100), cumulative=True,
                        density=True, histtype="step")
    axes[1, 1].set(xlim=(0, 50), ylim=(0.5, 1.1),
                   xlabel="total dark", ylabel="cumulative fraction")
    fig.tight_layout()

    base = Path(darkfile)
    base.parent.mkdir(parents=True, exist_ok=True)
    plot_file = base.with_suffix(".png")
    image_file = base.with_name(base.name + "2.jpg")
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)
    plt.imsave(image_file, np.clip(d1, -20, 100), cmap="gray",
               vmin=-20, vmax=100, origin="lower")
    return plot_file, image_file

