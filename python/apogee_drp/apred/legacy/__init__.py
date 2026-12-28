"""Older apred modules kept for reference.

Nothing in the pipeline, the ``bin/`` scripts or the tests imports these
modules.  They are early versions, one-off analysis scripts and commissioning
tools that were moved out of :mod:`apogee_drp.apred` so that the main programs
(``ap3d``, ``ap2d``, ``ap1dvisit``, ``rv``, ...) are easier to find.  They are
not maintained and some may no longer run.

====================  ==========================================================
Module                What it was
====================  ==========================================================
``qa_orig``           Earlier version of :mod:`apogee_drp.apred.qa`
``qahack``            Modified copy of the QA code
``getsnr``            One-off S/N script (``doit``)
``makeskyhtml``       Sky-fiber HTML pages (``makeSkyHTML``)
``commissNplots``     Commissioning plots: throughput, persistence, tellurics
``domeFlatPeaks``     Dome flat fiber peak finding and trace matching
``ap2dprofile``       2-D Gaussian fiber profile experiments
``rv_drew``           Experimental copy of :mod:`apogee_drp.apred.rv`
``rv_drew2``          Second experimental copy of :mod:`apogee_drp.apred.rv`
``rvcomp``            RV assessment across fields and visits
``rvgrid``            Build a synthetic grid for RVs (``mkgrid``)
``oldcal``            Old cal-par and dark/flat plot helpers (see ``apred.cal``)
``makehist``          Run the ``makehist`` dark-histogram command for a night
``apquick_utah``      Quick-look reduction runs at Utah
``lsfmap``            LSF parameter maps and plots
``through``           Throughput plot
``vers_comp``         Compare two reduction versions
``comp``              Compare ap1D and apCframe products
``incremental``       Link an old reduction version into a new one
``mjdcube``           Build an MJD data cube
``visit_bak082326``   Snapshot of ``apred/visit`` (Aug 2026); not importable
====================  ==========================================================
"""
