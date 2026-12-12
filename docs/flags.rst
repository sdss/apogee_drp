*************
Quality Flags
*************


STARFLAG Quality Bitmask
========================

The ``STARFLAG`` bitmask is used throughout the APOGEE reduction pipeline
to record warnings and failures associated with individual visit spectra,
radial velocity determination, and combined spectra.

The same bit definitions are used at the visit and star levels, but the columns have different names:

- individual visit spectra: ``VISITFLG`` keyword in the ``apVisit`` header, and the ``VISITFLAG`` column
  in the ``allVisit`` summary file and the ``visit`` database tables,
- combined stellar spectra: ``STARFLAG`` in the ``apStar`` files, the ``allStar`` summary file and the
  ``star`` database tables.  ``ANDFLAG`` gives the bitwise AND of the visit flags.

Bits flagged as BAD below (``BAD_PIXELS``, ``VERY_BRIGHT_NEIGHBOR``, ``BAD_RV_COMBINATION`` and ``RV_FAIL``)
exclude a visit from the RV fit and the combined spectrum.

Because ``STARFLAG`` accumulates information from multiple processing
steps, a single value may contain bits that were set at different stages
of the pipeline. For example, some bits describe issues detected in an
individual visit spectrum, while others describe problems identified
during radial-velocity fitting or during construction of the combined
spectrum.

At the combined-spectrum level, the ``STARFLAG`` represents
the bitwise OR of all visit-level ``STARFLAG`` values plus any additional
flags generated during combination and RV processing.

Interpreting STARFLAG
---------------------

Each bit corresponds to a specific warning or failure condition.
Multiple conditions may be present simultaneously.

To test whether a bit is set:

.. code-block:: python

    bad = (starflag & 2**bitnum) != 0

For example:

.. code-block:: python

    low_snr = (starflag & 2**4) != 0

checks whether the ``LOW_SNR`` bit is set.

A ``STARFLAG`` value of zero indicates that none of the documented
``STARFLAG`` bits are set. It does not necessarily guarantee that the
spectrum is suitable for every science use case.


Visit and Combined STARFLAG Values
----------------------------------

At the visit level, ``VISITFLAG`` describes the quality of an individual
visit spectrum and may include flags set during visit reduction and
radial-velocity analysis.

At the combined-spectrum level, ``STARFLAG`` summarizes the quality of
the combined spectrum. This value generally includes the bitwise OR of
the visit-level ``VISITFLAG`` values, together with any additional
bits set during radial-velocity analysis or spectral combination.

In this way, ``STARFLAG`` should be interpreted as an accumulated quality
summary. Users interested in the detailed origin of a flag should compare
the visit-level and combined-level values.


STARFLAG Bit Definitions
------------------------

.. list-table::
   :widths: 8 30 62
   :header-rows: 1

   * - Bit
     - Name
     - Description
   * - 0
     - ``BAD_PIXELS``
     - More than 20% of the spectrum's pixels are bad: BAD
   * - 1
     - ``COMMISSIONING``
     - Commissioning data (MJD<55761), non-standard configuration, poor LSF: WARN
   * - 2
     - ``BRIGHT_NEIGHBOR``
     - A star in an adjacent fiber on the detector is more than 10 times brighter (2.5 mag in H): WARN
   * - 3
     - ``VERY_BRIGHT_NEIGHBOR``
     - A star in an adjacent fiber on the detector is more than 100 times brighter (5 mag in H): BAD
   * - 4
     - ``LOW_SNR``
     - Spectrum has low signal-to-noise (S/N<5)
   * - 5
     - ``UNUSED``
     - Bit no longer used
   * - 6
     - ``UNUSED``
     - Bit no longer used
   * - 7
     - ``UNUSED``
     - Bit no longer used
   * - 8
     - ``UNUSED``
     - Bit no longer used
   * - 9
     - ``PERSIST_HIGH``
     - Spectrum has significant number (>20%) of pixels in high persistence region: WARN
   * - 10
     - ``PERSIST_MED``
     - Spectrum has significant number (>20%) of pixels in medium persistence region: WARN
   * - 11
     - ``PERSIST_LOW``
     - Spectrum has significant number (>20%) of pixels in low persistence region: WARN
   * - 12
     - ``PERSIST_JUMP_POS``
     - Spectrum shows an obvious positive jump in the blue chip: WARN
   * - 13
     - ``PERSIST_JUMP_NEG``
     - Spectrum shows an obvious negative jump in the blue chip: WARN
   * - 14
     - ``UNUSED``
     - Bit no longer used
   * - 15
     - ``UNUSED``
     - Bit no longer used
   * - 16
     - ``SUSPECT_RV_COMBINATION``
     - RVs from synthetic template differ significantly (~2 km/s) from those from combined template: WARN.
       Not set by version 1.6.
   * - 17
     - ``SUSPECT_BROAD_LINES``
     - Cross-correlation peak with template significantly broader than autocorrelation of template
       (RV_AUTOFWHM > 300 km/s): WARN
   * - 18
     - ``BAD_RV_COMBINATION``
     - RVs from synthetic template differ very significantly (~10 km/s) from those from combined template: BAD.
       Not set by version 1.6.
   * - 19
     - ``RV_REJECT``
     - Rejected visit because cross-correlation RV differs significantly from least squares RV
       (see `Radial Velocities <rv.html>`_)
   * - 20
     - ``RV_SUSPECT``
     - Suspect visit (but used!) because cross-correlation RV differs slightly from least squares RV
   * - 21
     - ``MULTIPLE_SUSPECT``
     - Suspect multiple components from Gaussian decomposition of cross-correlation
   * - 22
     - ``RV_FAIL``
     - RV determination failed
   * - 23
     - ``SUSPECT_ROTATION``
     - Suspect rotation: cross-correlation peak with template significantly broader than autocorrelation of template.
       Not set by version 1.6.
   * - 24
     - ``MTPFLUX_LT_75``
     - The fiber's MTP block has a dome-flat throughput below 75% of the brightest block: WARN
   * - 25
     - ``MTPFLUX_LT_50``
     - The fiber's MTP block has a dome-flat throughput below 50% of the brightest block: WARN.
       In version 1.6 these visits are down-weighted (uncertainties x3) in the combined spectrum.

Deprecated or Unused Bits
-------------------------

Some ``STARFLAG`` bits are retained for backwards compatibility even
though they are no longer set by the current pipeline (``SUSPECT_RV_COMBINATION``,
``BAD_RV_COMBINATION`` and ``SUSPECT_ROTATION`` in version 1.6).  Older data products,
such as DR17, may still have these bits set with their historical meaning.  Bits marked
``UNUSED`` are not set, and bit 31 is reserved.


Recommended Usage
-----------------

The appropriate use of ``STARFLAG`` depends on the science case. Some
bits indicate severe problems that usually warrant excluding a spectrum,
while others are warnings that may or may not matter for a particular
analysis.

For conservative analyses, users may wish to exclude spectra with serious
quality problems such as failed reductions, unreliable radial velocities,
severe contamination, or bad combined spectra. For less restrictive
analyses, warning-level bits such as low-level persistence or possible
throughput issues may be acceptable.

Users should inspect the individual bits rather than applying a single
``STARFLAG == 0`` requirement unless a very clean sample is required.

