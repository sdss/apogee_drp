"""Matplotlib helpers that work across the matplotlib versions the pipeline runs on.

``mpl_toolkits.axes_grid1.colorbar`` was deprecated in matplotlib 3.5 and
removed in 3.6, so importing it failed on current stacks (and took every
module that imported ``apred/qa.py`` down with it, including ``apred/rv.py``).
:func:`colorbar` is a drop-in replacement for its ``colorbar`` function.
"""


def colorbar(mappable, cax, orientation="vertical", **kwargs):
    """Draw a colorbar for ``mappable`` in the axes ``cax``.

    Replaces ``mpl_toolkits.axes_grid1.colorbar.colorbar``, using the figure's
    own colorbar method (matplotlib 3.3 and later).

    Parameters
    ----------
    mappable : matplotlib.cm.ScalarMappable
        The image or scatter plot the colorbar describes.
    cax : matplotlib.axes.Axes
        Axes to draw the colorbar in (e.g. from ``make_axes_locatable``).
    orientation : str, optional
        'vertical' (default) or 'horizontal'.
    **kwargs
        Passed on to :meth:`matplotlib.figure.Figure.colorbar`.

    Returns
    -------
    matplotlib.colorbar.Colorbar
    """
    return cax.figure.colorbar(mappable, cax=cax, orientation=orientation, **kwargs)
