********
Overview
********

This is an overview of the APOGEE reduction pipeline.  The software is a combination of IDL and Python programs as well as some shell scripts
written by David Nidever, Jon Holtzman, Drew Chojnowski and others from 2010 onward.  Large parts of the pipeline have been translated from
IDL to Python for SDSS-V.  In version 1.6, spectral extraction (AP2D), the calibration-file wrappers for the wavelength and FPI solutions,
radial velocities, and visit combination are in Python, while the standard AP3D and AP1DVISIT steps still run IDL routines.

The most complete published description of the APOGEE reduction pipeline is `Nidever et al. (2015) <https://arxiv.org/abs/1501.03742>`_.
This page notes where SDSS-V and version 1.6 differ from that description.

Types of Processing
===================

There are two types of APOGEE reduction processing: (1) daily, and (2) full reduction.  The daily processing happens every afternoon
and reduces last night's data using the latest version of the pipeline software.  The full reduction reprocesses all of the
SDSS-V data with a single, uniform version of the software, and is used for internal (IPL) and public data releases.
DR21 was produced with version 1.6.

Processing Steps
================

Below are the main processing steps.

1. Plan files
-------------

The pipeline uses human readable "plan files" which describe chunks of data.  In the past these corresponded to data taken for a single plate.
Now they correspond to exposures taken on a given field and robot configuration.  The plan files also include the names of the calibration
products to use for the reduction of the exposures.


2. Calibrations
---------------

There are master calibration products that are updated as needed (roughly yearly, and after instrument work), and daily calibration
products that are made from each night's calibration exposures.  Master calibrations include the detector, dark, flat, bad pixel mask,
fiber-trace reference, sparse/model PSF, Littrow, persistence, and LSF products.  Some are instrument-specific: in version 1.6 the Littrow
ghost and persistence masks are used for APOGEE-N but not APOGEE-S.

The daily products are PSF, Flux, Wave (the daily wavelength solution), and WaveFPI.  They are processed in that order, with
independent jobs parallelized on the Utah computer cluster.  See `Calibration Files <cal.html>`_ for details.

3. APRED
--------

The heart of the reduction pipeline is ``apred``.  It has three main steps:

 1. AP3D: Collapse of the up-the-ramp data cube.
 2. AP2D: Extraction of spectra.
 3. AP1DVISIT: Sky and telluric correction, dither combination.

AP3D is run at the exposure level first; AP2D and AP1DVISIT are then parallelized over plan files.

**AP3D** takes the 3D up-the-ramp data cube for each exposure and detector and collapses it to a 2D image.  It identifies cosmic rays
and saturated reads and fixes the affected pixels where possible.  Dark current is removed and the final 2D image (ap2D file) is
flat fielded.  The ap2D files contain the image, its uncertainties, and a pixel mask.

**AP2D** extracts the 300 fibers to 1D from the 2D images.  During the plate era, a dome flat was taken for each plate and used for
extraction.  With the FPS these between-exposure dome flats are no longer taken.  Instead, extraction uses a model PSF (``apPSFModel``)
that combines empirical flat-field profiles with SparsePak calibration exposures, which constrain the extended wings of the profiles.
The trace shifts are measured for each exposure and applied to the profiles, so a dome flat is not needed for every configuration.  If no
model PSF is specified, the pipeline falls back to a "library" of dome flats (``psflibrary``).

A relative flux calibration using a daily apFlux calibration file (generated from a dome flat) is then applied to remove fiber-to-fiber
throughput and relative spectral-response variations (see `Flux Calibration <fluxcal.html>`_).  At the end of AP2D a wavelength solution
is attached to the output ap1D file, and the wavelengths of on-sky exposures are shifted to correct for instrumental drifts.  When the two
simultaneous FPI fibers have enough flux, the shift is measured from the FPI lines; otherwise the night-sky emission lines are used.  See
`FPI <fpi.html>`_ for how the `Fabry-Perot Interferometer <https://en.wikipedia.org/wiki/Fabry%E2%80%93P%C3%A9rot_interferometer>`_ is used.

**AP1DVISIT** first performs corrections on each exposure and then combines multiple exposures at the end.  Sky fibers are used to remove
the sky continuum and line emission from each fiber.  Hot star ("telluric") spectra are used to fit a model of the telluric absorption
from CH4, CO2 and H2O and how it changes across the field.  This is then used to divide out the telluric absorption in each spectrum.
Because APOGEE spectra are slightly undersampled, observations are taken at two different spectral dither shifts (offset by ~0.5 pixels
in the spectral dimension) to recover good sampling.  To combine these two sets of exposures, a precise dither shift is calculated between
the exposures using the data themselves.  The spectra are then combined on a fiber-by-fiber basis using the measured shifts and
sinc interpolation.  Finally, the spectra are flux calibrated using a 5th order polynomial fit to the telluric stars to get the correct
spectral shape, and the 2MASS H-magnitudes to set the absolute flux scale (see `Flux Calibration <fluxcal.html>`_ for more details).
The final product is apVisit files for each star.  The visit-level quality flags are stored in the ``VISITFLG`` header keyword of the
apVisit file and in the ``VISITFLAG`` column of the summary tables (see `Quality Flags <flags.html>`_).

4. Radial Velocities
--------------------

Radial velocities (RV) are determined on a star-by-star basis using the `Doppler <https://doppler.readthedocs.io/en/latest/>`_ software.
This fits a Cannon model to the data,
determining Teff, logg, [Fe/H] and radial velocity in the process.  It fits all of the visit spectra simultaneously, using
a single set of stellar parameters, but a separate radial velocity for each spectrum.  The model spectrum is convolved with the
correct LSF (line spread function) for each visit spectrum.  Visits from APO and LCO are processed separately; they are not combined.

In daily processing, each time a star is observed all of the existing visit spectra for that star are refit with Doppler.  This means that
there will be multiple versions of RVs for each visit spectrum based on the latest visit MJD (Modified Julian Date).  This is why there are
the "visit_latest" and "star_latest" tables in the APOGEE database (see `Data Access <access.html>`_).  They have the summary information at
the visit and star level using the latest run of Doppler.  The RV processing is parallelized over each object.
See `Radial Velocities <rv.html>`_ for the selection of visits and the RV flags.

5. Visit Combination
--------------------

After the RVs have been determined, the visit spectra are combined into a single combined spectrum (apStar) on a rest wavelength scale.
This is performed in the same processing step as the RVs on a star-by-star basis.  Only visits that pass the quality cuts and have an
accepted RV (``GOODVISIT``) are combined.  Each visit is shifted to the rest frame, resampled onto the logarithmic apStar wavelength grid,
divided by a smooth continuum (a 501-pixel median filter followed by Gaussian smoothing), and combined with inverse-variance weights.
Pixels affected by persistence or strong sky-line residuals have their uncertainties inflated, and visits flagged ``MTPFLUX_LT_50`` have
their uncertainties multiplied by three.  The continuum shape is then restored using the median of the visit continua.

6. Quality Assurance
--------------------

After the data processing has finished, a number of quality assurance plots and webpages are generated (see `Quality Assurance <qa.html>`_).
