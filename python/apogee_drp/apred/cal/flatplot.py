"""Flat-field diagnostic image."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def flatplot(flat, file):
    """Save a grayscale image of a flat field (IDL ``flatplot``).

    Parameters
    ----------
    flat : array-like, shape (ny, nx)
        The flat, about 1.  Shown clipped to 0.5-1.5.
    file : str or Path
        Output name; the suffix is replaced by ``.jpg``.

    Returns
    -------
    output : Path
        The JPEG written.
    """
    output = Path(file).with_suffix(".jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output, np.clip(np.asarray(flat), 0.5, 1.5), cmap="gray",
               vmin=0.5, vmax=1.5, origin="lower")
    return output

