**************************
Fabry-Perot Interferometer
**************************

A Fabry-Perot Interferometer (FPI) was installed for both APOGEE instruments in SDSS-V to improve the
wavelength calibration and the radial velocity precision.  The FPI produces a dense, regular comb of emission
lines across all three detectors.  It is used in two ways: full-frame FPI calibration exposures (all 300 fibers)
taken with the daily calibrations, and two dedicated fibers that see the FPI simultaneously during science exposures.


APOGEE Wavelength Calibration with the FPI
==========================================

The processing in version 1.6 has the following steps.

1. Daily wavelength solution from the arc lamps
-----------------------------------------------

The arc lamp (ThArNe and UNe) exposures from several nearby nights (up to 7 nights within +/-10 days) are fit
simultaneously, allowing for dither offsets between groups of exposures.  This gives the absolute wavelength
reference for each fiber (``apWave-MJD`` files, made by ``wave.dailywave()``).  See `Calibration Files <cal.html>`_.

2. Precise FPI line wavelengths and wavelength solutions
--------------------------------------------------------

- The first full-frame FPI exposure of the night is used.
- The FPI lines are fit in every fiber, and the daily arc-lamp solution is used to convert their positions to wavelengths.
- The wavelength of each unique FPI line is the median over the fibers, with outlier rejection.
- The wavelength solution of each fiber is then refit using these FPI line wavelengths.
- This is done by ``fpi.dailyfpiwave()`` (called by ``mkfpi.pro`` via ``makecal --fpi``) and produces the ``apWaveFPI`` files.
  It runs every day with the daily calibration products.

3. Correct each science exposure using the 2 FPI fibers
-------------------------------------------------------

- During science exposures, two fibers are illuminated by the FPI: rows 75 and 225 for APOGEE-N and rows 87 and 218
  for APOGEE-S (counting from zero).
- The FPI lines in these two fibers give a precise measurement of the pixel shift relative to the start of the night.
  A smooth surface is fit to the shifts and used to correct the wavelength solution of every fiber.
- This is run by the ``ap1dwavecal`` program (``fpi.fpi1dwavecal()``), which is called at the end of AP2D.
- If there is no usable FPI calibration for the night, or the two FPI fibers do not have enough flux in the exposure,
  the night-sky emission lines are used to measure the shift instead (``wave.ap1dwavecal()``), as was done before the FPI.

4. Dither shift and combination
-------------------------------

- The dither shift between science frames is measured, as before, by cross-correlating the two science spectra, and a
  low-order polynomial is fit to the shifts as a function of fiber.
- The dither shifts are used to combine the frames, and the wavelengths are shifted by the same amount, so the final
  apVisit wavelength arrays are consistent with the combined spectra.
- This is done in ``apdithershift.pro`` and ``apdithercomb.pro`` during AP1DVISIT.
