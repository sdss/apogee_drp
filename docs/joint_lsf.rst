Joint airglow and FPI LSF calibration
=====================================

The native calibration fitter can combine sky airglow and Fabry--Perot
interferometer (FPI) spectra. Airglow anchors the instrumental profile; regularly
spaced FPI peaks supply dense shape information across each detector.
One instrumental solution is fitted per fiber across all three chips, using
the existing native-pixel polynomial coordinate. The default independent mode
can be replaced by a shared-source ensemble fit using ``fpi_shared=True``.

An FPI peak is modeled as the instrumental LSF convolved with a separate
intrinsic resonance profile. Its intrinsic width is fitted rather than included
in the exported instrumental coefficients. The default is a Lorentzian, the
local approximation to an etalon resonance. A Gaussian comparison is available;
Gaussian convolution broadens both Gaussian components and correctly changes
Hermite amplitudes. The intrinsic profile choice remains a modeling assumption
to validate with contemporaneous data. It is not implemented by subtracting one width in quadrature
while leaving the rest of the profile unchanged.

Usage
-----

.. code-block:: python

    from apogee_drp.utils.native_lsf import NativeLSFCalibration

    calibration = NativeLSFCalibration.fit(
        sky_files,                   # wavelength-calibrated native a,b,c spectra
        fpi_files=fpi_files,          # extracted FPI a,b,c spectra
        fpi_options={"observatory": "apo"},  # or "lco"
    )
    calibration.write(
        sky_files, output_chip_files, global_output="apLSF-global.fits",
    )
    calibration.plot_diagnostics("lsf-diagnostics.pdf")

The production builder also accepts ``build_lsf(..., fpiid=fpi_exposures)`` and
processes those exposures with the same dark/flat/PSF/wavelength calibrations.
Alternatively ``fpi_files`` supplies already extracted spectra. ``mklsf`` forwards
these options. The ``examples/build_native_lsf.py`` entry point exposes
``--fpi-files``, ``--fpi-catalog``, ``--fpi-peaks`` and intrinsic-profile options.
Leaving FPI inputs out retains the airglow-only path.

For detailed per-fiber source/peak PDFs, add
``fpi_options={"observatory": "apo", "diagnostic_directory": "joint-diagnostics"}``.
These optional plots refit line-specific nuisance values for display; the
calibration coefficients are unchanged.

Peak identification and wavelength shifts
-----------------------------------------

The existing ``data/arclines/fpi_peaks-n.fits`` and ``fpi_peaks-s.fits`` provide
fiducial positions and approximate dispersion. Without a saved peak table,
peaks are detected directly in the data, independent of exact catalog
wavelengths. ``use_fpi_catalog_positions=True`` enables a catalog-restricted
search when desired. Their ``SIGMA`` columns describe observed Gaussian widths,
not intrinsic etalon widths, and are never used as intrinsic-width constraints.
The local initializer uses the binned-Gaussian peak model used by DRP's FPI
routines without importing their full reduction/database dependencies.

A matching ``apFPILines``/``asFPILines`` file is found automatically beside the
extracted spectra, or supplied through ``fpi_peak_table``. Its successful native
centers initialize detection; the raw flux, errors and masks still determine the
joint fit. Exact absolute FPI wavelengths are not required. Every selected
central peak has a free center, amplitude and constant/linear background.

Four neighboring peaks contribute tails with relative positions and amplitudes
from the Gaussian seeds. Core windows are disjoint, with at most six native
pixels on either side; FPI wings alone are not used to set the instrument's
broad wing component. Airglow windows retain the wider profile support and known
OH doublets. Overlapping sky samples are assigned once in the joint fit, with
held-out windows taking priority to avoid train/validation leakage. By default up to 32 evenly distributed FPI peaks per chip are used;
``max_fpi_lines_per_chip=None`` retains all acceptable peaks.

FPI spectra without wavelength extensions are supported. The fiducial median
pixel/wavelength relation supplies an approximate dispersion for expressing the
intrinsic width; native peak positions and the instrumental shape do not depend
on precise absolute fiducial wavelengths. The proxy is recorded in provenance.
A measured wavelength solution is preferable for precise velocity-width units.
Sky files still require the wavelength solution and measured chip offsets used
by the native fitter.

Intrinsic profile controls
--------------------------

``fpi_options`` accepts:

* ``intrinsic_profile="lorentzian"`` or ``"gaussian"``.
* ``intrinsic_fwhm_kms=1.3``: an initial guess, not an imposed 10% width.
* ``intrinsic_bounds=(0, 5)``: explicit FWHM bounds in km/s.
* ``reference_wavelength=16000``: Angstrom reference for that width.
* ``width_law="constant_frequency"``: default etalon linewidth model; velocity
  FWHM scales with wavelength. ``"constant_velocity"`` is an alternative.
* ``fit_intrinsic=False``: fix the declared width instead of fitting it.
* ``intrinsic_prior=(mean, sigma)``: optional external Gaussian constraint on
  the FWHM; no prior is imposed by default.

In the independent comparison mode, the intrinsic width is fitted per fiber. The joint sky/FPI data
break the width degeneracy; a free instrumental width and a free intrinsic
width cannot be inferred reliably from FPI peaks alone. The reported linearized
uncertainty includes fitted nuisance-parameter correlations, conditional on the
adopted profile, dispersion map and common-instrument assumption. Source-shape,
illumination and time-dependent calibration systematics are not included.

Diagnostics and compatibility
-----------------------------

The standard packed vectors, profile cubes and ``GLOBAL_LSF`` model contain
only the instrumental LSF. Existing visit/apStar conversion therefore applies
no extra intrinsic FPI broadening to stellar models.

``FIBER_STATUS`` adds ``FPI_FWHM``, ``FPI_ERR``, ``FPI_FIT`` and ``FPIQUAL``. Full metadata,
per-source held-out residuals and selection counts are in each model's
``joint_fpi`` diagnostics. Widths at bounds, poorly constrained widths and
unknown or mismatched exposure dates are flagged. ``JNTFPI`` and ``FPIWARN``
propagate to visit/apStar headers; row-matched apStar tables add
``NATIVE_JOINT_FPI`` and ``NATIVE_FPI_WARN``. A passing numerical fit is not a
science-accuracy certification.

The run-wide diagnostic PDF adds an FPI-width/residual/coverage page. Detailed
PDFs overlay the appropriate source-broadened model on each measured peak and
identify training versus held-out lines. Do not compare an unbroadened
instrument profile directly to an FPI peak.

When FPI data are insufficient or a joint optimization fails, the default ``fpi_fallback="airglow"`` attempts
an airglow-only fit and records ``AIRGLOW_FALLBACK``. Use ``fpi_fallback="raise"``
to require a joint solution. If that airglow fit also fails, existing neighboring-
fiber filling and its flags apply. Missing FPI data never imply zero source width.

The shared instrumental LSF assumes the exposures represent the same instrument
state. Dates more than one day apart are rejected by default. This is a
configurable sanity check, not proof that closer exposures have identical LSFs.
``allow_time_mismatch=True`` explicitly permits an engineering experiment but
sets ``EXPERIMENTAL_TIME_MISMATCH``. It does not establish a valid common LSF.

Validation so far
-----------------

Tests cover independent numerical convolution, analytic derivatives, source
width recovery, cross-fiber wavelength mapping, separate instrumental widths,
held-out pixel isolation, sparse/block solver agreement, product round trips,
and builder integration. Source broadening is excluded from exported models.
Same-night APO sky exposure 40030031 and FPI exposure 40030009 provide the real
comparison. Their dates are 2021 December 17 08:22 UTC and December 16 23:09 UTC,
respectively. The older cross-year comparison with FPI exposure 57380009 remains
an engineering test, not an absolute source-width calibration.

Acceptance tolerances and shared source constraints
---------------------------------------------------

``wing_fraction_tolerance=0.005`` allows small soft-penalty excursions of the
wing mixture fraction outside [0, 0.4] (0.5 percentage points). Such fits carry
``FIELD_BOUND_TOLERANCE`` and record the actual extrema and tolerance. This is
a warning, not rejection. Set ``0.0001`` to reproduce the earlier acceptance
threshold. Larger excursions, nonfinite fields, nonpositive core widths, and
wing widths below the core width still fail. Polynomial profiles are not
clipped or changed by this check. Boundary warnings should be inspected before
using the calibration; acceptance alone does not establish fit accuracy.

Within a single exposure, a given FPI resonance has one source wavelength and
intrinsic profile shared by fibers. The independent per-fiber mode fits these
separately for comparison. The ensemble mode below enforces the shared source.
A common wavelength does not imply a common detector pixel.

Shared FPI source across fibers
-------------------------------

Use this mode for spectra illuminated by the same etalon source. The fit has:

* One intrinsic FWHM shared by all fitted fibers, with the selected wavelength
  law. The default is a Lorentzian with constant-frequency width; the quoted
  velocity FWHM is evaluated at 16,000 Angstrom.
* One fitted wavelength for each identified FPI resonance in this exposure.
  Approximate catalog wavelengths identify the resonance, rather than fixing
  its exact wavelength. Fiber-local Gaussian peak numbers are not source IDs.
* Separate native-pixel instrumental LSF polynomials for each fiber, plus
  per-chip polynomial corrections to the initial wavelength-to-pixel map.
  H1/H2 remain fixed; the existing H3--H5 instrumental model is retained.

.. code-block:: python

    from apogee_drp.utils.native_lsf import NativeLSFCalibration

    if __name__ == "__main__":
        calibration = NativeLSFCalibration.fit(
            sky_files,
            fpi_files=fpi_files,
            fpi_shared=True,
            fill_missing=False,  # inspect measured solutions before filling
            fpi_options={
                "observatory": "apo",
                "reference_fiber": 22,
                "correction_degree": 2,
                "workers": 4,
            },
        )
        calibration.plot_diagnostics("lsf-diagnostics.pdf")

The reference fiber must be included and usable. Its wavelength-map correction
is fixed to zero, removing the ambiguity between a common source shift and a
shift of every fiber's map. Fitted source wavelengths inherit this reference
map's absolute calibration. The other fibers have quadratic corrections by
default (``correction_degree=0..3``); these corrections do not force a common
instrumental LSF. Actual per-fiber wavelength extensions supply the dispersion.
For raw FPI spectra without wavelength extensions, the same-night sky maps are
the starting maps, corrected during fitting. The median-catalog proxy is not
used for the ensemble's velocity-width conversion. Corrections to the map's
local scale also enter the conversion from intrinsic velocity width to pixels.

A sparse pixel likelihood projects out amplitudes and backgrounds. Its default
block solver eliminates local fiber parameters before solving the shared source
system. ``solver="sparse"`` retains the generic sparse comparison optimizer.
Nonconvergence raises instead of exporting a partial fit. Input failures and
instrumental-field rejections are recorded; the source-fit contributors and
exported models may differ and should be inspected. The ensemble never falls
back silently to independent source widths. ``on_error="raise"`` aborts on
invalid requested fibers; the default records them. Existing neighbor filling
remains available through ``fill_missing`` and retains its provenance.

Preparation uses up to four worker processes, reading the peak table once in
the parent. For eight or more fibers, the same worker count also evaluates the
per-fiber pixel likelihoods in parallel; ``evaluation_workers`` can override
that count. Shared source updates and convergence decisions remain joint in
the parent process. Guard script entry points as above; ``workers=1`` selects serial
preparation when called inside another process pool. The production builder
accepts ``build_lsf(..., fpi_shared=True)`` with one FPI exposure. Separate FPI
exposures must not be averaged in this mode, because drifting resonances would
look like extra intrinsic width. The example calibration command has
``--shared-fpi`` and ``--reference-fiber`` options.

For repeated solver comparisons, the lower-level ``fit_shared_native`` accepts
``prepared=prepare_ensemble(...)`` and avoids loading the same windows again.
Use unchanged inputs, fibers and selection options; this is explicit data reuse,
not an automatically invalidated disk cache. ``initial_models`` optionally
supplies existing native models as starting values with matching geometry,
polynomial degree and Hermite order.

When ``output_directory`` is supplied, the block solver saves an atomic
``optimizer-checkpoint.npz`` after accepted steps. Repeating the same fit there
resumes it; data/model fingerprints prevent reuse for different inputs. This
checkpoint is explicitly not an instrumental calibration, and calibration
products are exported only after convergence and final checks. Use a new output
directory when changing data or model assumptions. The example command stores
this state under ``shared-fit`` in its output directory. ``--max-nfev`` controls
the evaluation limit per run. ``ftol`` (``--ftol``) controls relative-cost
convergence, defaulting to ``1e-5`` for the shared calibration interface. Use
``2e-7`` for a stricter convergence check.
The tolerance is recorded in the output. A request for a tighter tolerance
resumes a previously converged checkpoint instead of simply reusing it.
``--correction-degree`` and ``--workers`` expose
the corresponding shared-fit settings.

Source values, per-fiber map corrections, contributor/rejection records and
solver information are in ``calibration.provenance["shared_fpi"]`` and survive
normal calibration-file export. Per-fiber ``joint_fpi`` diagnostics explicitly
mark the source as shared. Exported coefficients still describe only the
instrumental LSF. Neighboring FPI tails retain their measured seed area ratios
and offsets, as in the independent fitter; this remains a profile-model
approximation to assess in residuals.

Validation and diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~~

``ensemble_lsf.validate_shared_calibration`` evaluates held-out profiles without
updating the shared source, instrumental coefficients or map corrections.
Any validation subset, including one fiber without the reference fiber, may
be inspected using the source already learned by the full fit. The source
wavelength of a held-out peak is learned from training pixels in
other fibers. Held-out measurements in the validation fiber never enter that
likelihood. Window selection, starting values and fixed neighboring-peak seeds
are data-derived, so these are conditional diagnostics rather than a completely
blind calibration test. For the shape diagnostic only, validation centers are refitted;
their displacement from the common prediction separately tests the wavelength
constraint. Thus good profile residuals and good wavelength residuals are
reported independently. Optional ``independent_models`` are evaluated on the
same held-out pixels and labeled according to their original source fit.

``ensemble_lsf.plot_shared_diagnostics(calibration, filename)`` plots the common
width, per-fiber instrumental widths, map corrections and validation residuals.
Pass the validation result to show held-out centroid offsets, and independent
models to overlay earlier width estimates. Equality of the shared output widths
is an imposed constraint, not itself evidence that the calibration is accurate.
Formal statistical errors marginalize over fitted nuisance parameters, without
rescaling to unit chi-square. They exclude profile assumptions, active-bound
and calibration systematics. Check held-out residuals and rejected fibers before
adopting a production calibration.
