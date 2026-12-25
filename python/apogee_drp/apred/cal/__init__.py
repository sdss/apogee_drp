"""APOGEE calibration builders: the Python version of IDL ``makecal``.

The command-line ``makecal`` script calls :func:`makecal.makecal`, which
builds one calibration product with the builder registered for its type.
The modules, by group:

Orchestration
    :mod:`.makecal`        the builder registry, :func:`~.makecal.makecal`
                           and the ID=1 batch mode
    :mod:`.dependencies`   which calibrations each product needs
    :mod:`.index`          reading the master calibration file
                           (``readcal``, ``getcal``, ``getnums``)
    :mod:`.utils`          build locks and frame averaging

Master calibrations (rebuilt rarely, listed in the master calibration file)
    :mod:`.detector`       apDetector: gain, read noise, linearity
    :mod:`.dark`           apDark, apDarkRate
    :mod:`.flat`           apFlat
    :mod:`.bpm`            apBPM, bad-pixel mask
    :mod:`.littrow`        apLittrow ghost mask
    :mod:`.persistence`    apPersist mask
    :mod:`.lsf`            apLSF, line-spread function

Daily calibrations (made from one night's exposures)
    :mod:`.psfcal`         fiber traces, sparse, apPSF/apEPSF, model PSF
    :mod:`.fluxcal`        apFlux, apResponse
    :mod:`.wavecal`        arc, daily and multi-night apWave
    :mod:`.fpi`            apWaveFPI, and the PSF-library choice (getpsfcal)
    :mod:`.telluric`       apTelluric
    :mod:`.dailylsf`       daily apLSF (off by default)

Plots and web pages
    :mod:`.diagnostics`    dark and flat plots and summary pages

Generic numerics are in :mod:`apogee_drp.utils.numerics`.
"""

from .detector import aplincorr
from .index import getcal, getnums, readcal, readcalstr


__all__ = [
    "aplincorr",
    "getcal",
    "getnums",
    "readcal",
    "readcalstr",
]
