"""APOGEE calibration builders: the code behind :mod:`apogee_drp.apred.makecal`.

The command-line ``makecal`` script calls
:func:`apogee_drp.apred.makecal.makecal`, the Python version of IDL
``makecal``.  It builds one calibration product with the builder
registered for its type; the builders and their helpers are the modules
of this package, by group:

Orchestration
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

# Only the light master-file readers are imported here, so that
#  ``import apogee_drp.apred.cal.index`` does not load the builders.
from .index import getcal, getnums, readcal, readcalstr


__all__ = [
    "getcal",
    "getnums",
    "readcal",
    "readcalstr",
]
