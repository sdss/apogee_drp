"""Spectra for the nightly calibration builders.

The flux, wave and FPI builders measure unfluxed, wavelength-free
spectra: exactly what the ``2d`` step writes as an exposure's ap1X.  So
they read the ap1X instead of extracting into the ap1D path (design
``docs/design/ap2d-stage.md``, section 4.4).  The rule (decision 1): the
exposures directory holds only the stage's own ap1X and ap1D.  An
extraction with other settings is a builder's private file in its own
work directory under ``cal/``, deleted after use.

For each exposure, :meth:`BuilderSpectra.ap1x`:

1. Takes the extraction settings the builders have always used
   (:func:`builder_recipe`, as ``process()`` chose them): the given PSF,
   else the nearest complete apPSF of the same day, else the model PSF's
   dense PSF; extraction type 5 with a model PSF, else 4.  The ``2d``
   recipe of these exposure types is the same (``plan/recipe.py``,
   ``builder_psf``).
2. If the exposure's ap1X is up to date with these settings (its R2DXKEY
   card), uses it.  If there is none yet, makes it with
   :func:`apogee_drp.apred.ap2d.extract`, as the ``2d`` step would.
3. If the exposure's ap1X was made with other settings, extracts into
   the work directory ``cal/<instrument>/<product>/work/<name>/``
   instead, leaving the stage's file alone.

The work directory is removed when the ``with`` block ends.

Readers: :func:`read_frame` (HDULists per chip, as ``ApLoad.ap1D``),
:func:`read_spectrum` (arrays, as ``ApLoad.spectrum``) and
:func:`uncalibrated_frame` (an exposure's ap1X, else its ap1D, for nights
reduced before the ap1X existed).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..ap3d import Settings3D, default_settings

CHIPS = ("a", "b", "c")

# The builders' 3D settings, as they are today (M5c moved them here, values
# unchanged). The nightly ``3d`` step processes dome flats as 'psf' (CDS)
# and every other exposure as 'object' (up-the-ramp, cosmic rays), with the
# reference-output subtraction (ap3d.nightly_flavor, default_settings).
# The builders differ:
# - LAMP_3D: flats, fiber, sparse and dense PSF frames. IDL mkflat/mkpsf
#   called ap3dproc without usereference, and with /nocr but crfix left on
#   (nothing is detected, so nothing is fixed).
# - DARK_UTR_3D: the darks of a sparse PSF (IDL mkepsf: approcess with
#   /nocr and no nfs, so up-the-ramp).
# Putting the builders on the nightly settings (and on the fitted reference
# correction) is a separate, measured change (design doc, M5b/M5c notes).
# - ARC_UTR_3D, PERSIST_3D, FLUX_3D: the builders that went through the
#   old process() (IDL approcess): wave, LSF and FPI arcs up-the-ramp with
#   cosmic rays (nfs=0); persistence frames Fowler 1 with cosmic rays
#   (nfs=1); flux domes Fowler 1 without (nocr, nfs=1). Their BPM is the
#   dark's (approcess keyed it by darkid): pass bpmid=darkid.
LAMP_3D = default_settings("psf", use_reference=False).replace(fix_cosmic_rays=True)
DARK_UTR_3D = Settings3D(detect_cosmic_rays=False, up_the_ramp=True)
ARC_UTR_3D = Settings3D(up_the_ramp=True, nfowler=0)
PERSIST_3D = Settings3D(up_the_ramp=False, nfowler=1)
FLUX_3D = Settings3D(detect_cosmic_rays=False, fix_cosmic_rays=False,
                     up_the_ramp=False, nfowler=1)

# The night's PSF to trace with (as mkplan picks it)
from .utils import nearest_night_psf  # noqa: E402

__all__ = ["BuilderSpectra", "builder_recipe", "nearest_night_psf", "LAMP_3D", "DARK_UTR_3D",
           "ARC_UTR_3D", "PERSIST_3D", "FLUX_3D",
           "read_frame", "read_spectrum", "stage_ap1x_files",
           "uncalibrated_files", "uncalibrated_frame", "work_directory"]


def builder_recipe(load, num, psfid=None, modelpsf=None):
    """Extraction settings of a builder, as ``process()`` chooses them.

    Parameters
    ----------
    load : ApLoad
    num : int
        Exposure number.
    psfid : int, optional
        Trace PSF.  Default: the nearest complete apPSF of the same day,
        else the model PSF's dense PSF.
    modelpsf : int or str, optional
        Model PSF (extraction type 5).  None: extraction type 4.

    Returns
    -------
    dict
        psfid, modelpsf, exttype.

    Raises
    ------
    ValueError
        If no PSF can be chosen.
    """
    if modelpsf in (None, 0, "0", ""):
        modelpsf = None
    else:
        modelpsf = str(modelpsf).strip()
    if psfid in (None, 0, "0", ""):
        psfid = nearest_night_psf(load, num)
        if psfid is None and modelpsf is not None:
            psfid = int(modelpsf.rsplit("-", 1)[-1])
    if psfid is None:
        raise ValueError(f"No PSF for exposure {int(num):08d}: give psfid or modelpsf")
    return {"psfid": int(psfid), "modelpsf": modelpsf,
            "exttype": 5 if modelpsf is not None else 4}


def work_directory(load, product, name):
    """``cal/<instrument>/<product>/work/<name>/`` of a builder."""
    # cal/<instrument>/ is the parent of the wave directory
    caldir = Path(load.filename("Wave", num=0, chip="a")).parent.parent
    return caldir / str(product) / "work" / str(name)


def stage_ap1x_files(load, num):
    """The exposure's ap1X files in the exposures directory (a, b, c)."""
    outdir = os.path.dirname(load.filename("1D", num=int(num)))
    suffix = ".fits.fz" if "1X" in getattr(load, "fz_write", ()) else ".fits"
    files = []
    for chip in CHIPS:
        base = os.path.join(outdir, load.prefix + "1X-" + chip + "-%08d" % int(num))
        # An existing file of either name, else the name the 2d step writes
        for name in (base + ".fits.fz", base + ".fits"):
            if os.path.exists(name):
                break
        else:
            name = base + suffix
        files.append(name)
    return files


def _key_of(files):
    """R2DXKEY of a set of ap1X files, or None if any is missing or differs."""
    if not all(os.path.exists(f) for f in files):
        return None
    keys = {fits.getheader(f, 0).get("R2DXKEY") for f in files}
    return keys.pop() if len(keys) == 1 else ""


class BuilderSpectra:
    """The ap1X spectra a builder reads, and its work directory.

    Parameters
    ----------
    load : ApLoad
    product : str
        Product type, for the work directory (``flux``, ``wave``, ``fpi``).
    name : int or str
        Product name, for the work directory.
    clobber : bool, optional
        Re-extract even if the ap1X is up to date.
    unlock : bool, optional
        Passed to the extraction.
    verbose : bool, optional

    Examples
    --------
    >>> with BuilderSpectra(load, "flux", 58190013) as spectra:   # doctest: +SKIP
    ...     files = spectra.ap1x([58190013], modelpsf="...")[58190013]
    ...     flux = read_spectrum(files)["a"]["flux"]
    """

    def __init__(self, load, product, name, *, clobber=False, unlock=False,
                 verbose=False):
        self.load = load
        self.product = str(product)
        self.name = str(name)
        self.clobber = bool(clobber)
        self.unlock = bool(unlock)
        self.verbose = bool(verbose)
        self.workdir = work_directory(load, product, name)
        self.used_workdir = False

    def __enter__(self):
        # A work directory left by an interrupted build (the product lock
        # is held, so no other build is using it)
        self.cleanup()
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False

    def cleanup(self):
        """Remove the work directory (and the empty ``work/`` above it)."""
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        try:
            self.workdir.parent.rmdir()
        except OSError:
            pass

    def ap1x(self, nums, *, psfid=None, modelpsf=None):
        """ap1X files of the exposures with the builder's settings.

        Parameters
        ----------
        nums : int or sequence of int
        psfid, modelpsf : optional
            See :func:`builder_recipe`.  Without ``psfid`` one PSF is
            chosen for the whole list, the one nearest the first exposure,
            as ``process()`` chose it for the builders before.

        Returns
        -------
        dict
            Exposure number -> list of the a, b, c ap1X files.

        Raises
        ------
        RuntimeError
            If an extraction is missing its inputs or fails.
        """
        from .. import ap2d
        out = {}
        nums = [int(n) for n in np.atleast_1d(nums)]
        if nums:
            psfid = builder_recipe(self.load, nums[0], psfid=psfid,
                                   modelpsf=modelpsf)["psfid"]
        for num in nums:
            recipe = builder_recipe(self.load, num, psfid=psfid, modelpsf=modelpsf)
            key = ap2d.extraction_key(recipe["psfid"], recipe["modelpsf"], recipe["exttype"])
            existing = _key_of(stage_ap1x_files(self.load, num))
            if existing is None or existing == key:
                # 2. The stage's own ap1X: use it, or make it as the 2d step would
                res = ap2d.extract(num, self.load, recipe, clobber=self.clobber,
                                   unlock=self.unlock)
            else:
                # 3. The stage's ap1X has other settings: a private copy
                if self.verbose:
                    print(f"{num:08d}: the ap1X has other extraction settings; "
                          f"extracting into {self.workdir}")
                self.used_workdir = True
                res = ap2d.extract(num, self.load, recipe, outdir=str(self.workdir),
                                   clobber=True, unlock=self.unlock,
                                   remove_ap1d=False, compress=False)
            if res["status"] not in ("success", "skipped"):
                raise RuntimeError(f"Extraction of {num:08d} for {self.product} "
                                   f"{self.name}: {res['status']} {res['reason']}")
            out[num] = list(res["files"])
        return out


    # -- 3D in the work directory (master builders) -----------------------
    def twod_files(self, num):
        """The exposure's ap2D files (a, b, c) in the work directory."""
        return [str(self.workdir / Path(self.load.filename("2D", num=int(num), chip=c)).name)
                for c in CHIPS]

    def ap3d(self, nums, **options):
        """Process raw exposures into the work directory, always afresh.

        ``ap3d.process_exposures`` with the builder's own settings
        (``options``: calibration IDs, ``settings=`` a ``Settings3D`` such as
        :data:`LAMP_3D`, ``maxread``), written to the work directory instead of the exposures
        directory, so the stage's ap2D is neither read nor replaced.

        Returns
        -------
        dict
            Exposure number -> list of the a, b, c ap2D files.
        """
        from .. import ap3d
        nums = [int(n) for n in np.atleast_1d(nums)]
        self.used_workdir = True
        self.workdir.mkdir(parents=True, exist_ok=True)
        options.pop("overwrite", None)
        options.pop("clobber", None)
        options.pop("unlock", None)
        ap3d.process_exposures(nums, load=self.load, outdir=self.workdir,
                               overwrite=True, verbose=self.verbose, **options)
        return {num: self.twod_files(num) for num in nums}

    def process3d(self, nums, darkid=None, flatid=None, cmjd=None,
                  settings=ARC_UTR_3D, **options):
        """As :meth:`ap3d`, for the builders that used the old ``process()``:
        its settings (default :data:`ARC_UTR_3D`) and its BPM, the dark's."""
        return self.ap3d(nums, darkid=darkid, flatid=flatid, bpmid=darkid,
                         mjd=cmjd, settings=settings, **options)

    def frame(self, num, chip=None):
        """The work directory's ap2D of an exposure, as ``ApLoad.frame`` gives it."""
        files = dict(zip(CHIPS, self.twod_files(num)))
        chips = CHIPS if chip is None else (chip,)
        frames = {}
        for c in chips:
            with fits.open(files[c], memmap=False) as hdus:
                if len(hdus) < 4:
                    raise ValueError(f"2D frame does not contain the required extensions: {files[c]}")
                frames[c] = {"header": hdus[0].header.copy(),
                             "flux": np.asarray(hdus[1].data).copy(),
                             "err": np.asarray(hdus[2].data).copy(),
                             "mask": np.asarray(hdus[3].data).copy()}
        return frames if chip is None else frames[chip]

    def private(self, nums, *, psfid, modelpsf=None, waveid=None, skywave=False):
        """Extract into the work directory with settings of the builder's own.

        For builders whose extraction is not the ``2d`` step's, e.g. the LSF
        with wavelengths and the sky-line shift.  The same call to
        ``ap2dproc`` as ``process()``'s 2d stage, but written to the work
        directory (``ap1D`` names, as before).

        Parameters
        ----------
        nums : int or sequence of int
        psfid : int
            Trace PSF.
        modelpsf : int or str, optional
            Model PSF (extraction type 5).
        waveid : int, optional
            Wavelength solution added to the spectra.
        skywave : bool, optional
            Shift the wavelengths to the sky lines (needs waveid).

        Returns
        -------
        dict
            Exposure number -> list of the a, b, c files.
        """
        from ..ap2d import ap2dproc
        load = self.load
        self.used_workdir = True
        self.workdir.mkdir(parents=True, exist_ok=True)
        psf_file = str(Path(load.filename("PSF", num=int(psfid), directory=True))
                       / f"{int(psfid):08d}")
        model_file = None
        if modelpsf not in (None, 0, "0", ""):
            model_file = str(Path(load.filename("PSFModel", num=modelpsf, directory=True))
                             / str(modelpsf))
        wave_file = None
        if waveid is not None:
            wave_file = str(Path(load.filename("Wave", num=waveid)).parent
                            / f"{int(waveid):08d}")
        out = {}
        for num in [int(n) for n in np.atleast_1d(nums)]:
            # The work directory's ap2D if this build made one (ap3d,
            # process3d), else the exposures directory's
            twod = self.twod_files(num)
            if not all(os.path.exists(f) for f in twod):
                twod = [load.filename("2D", num=num, chip=c) for c in CHIPS]
            missing = [f for f in twod if not os.path.exists(f)]
            if missing:
                raise FileNotFoundError(f"Cannot extract exposure {num:08d}; missing ap2D files: "
                                        + ", ".join(missing))
            inpfile = str(Path(twod[0]).parent / f"{num:08d}")
            ap2dproc(inpfile, psf_file, extract_type=(5 if model_file else 4), load=load,
                     modelpsffile=model_file, wavefile=wave_file, skywave=skywave,
                     outdir=str(self.workdir) + "/", clobber=True, unlock=self.unlock,
                     verbose=self.verbose)
            files = []
            for chip in CHIPS:
                base = self.workdir / f"{load.prefix}1D-{chip}-{num:08d}"
                name = next((str(base) + s for s in (".fits", ".fits.fz")
                             if os.path.exists(str(base) + s)), None)
                if name is None:
                    raise RuntimeError(f"ap2dproc wrote no {base}.fits")
                files.append(name)
            out[num] = files
        return out


def read_frame(files):
    """The a, b, c HDULists of three chip files, as ``ApLoad.ap1D`` gives them."""
    frame = {chip: fits.open(f) for chip, f in zip(CHIPS, files)}
    frame["filename"] = files[0]
    return frame


def read_spectrum(files):
    """Arrays of three chip files, as ``ApLoad.spectrum`` gives them.

    Returns
    -------
    dict
        Chip -> dict with header, flux, err, mask (``(fiber, pixel)``),
        and wavelength/wcoef if the file has them.
    """
    spectra = {}
    for chip, filename in zip(CHIPS, files):
        with fits.open(filename, memmap=False) as hdus:
            if len(hdus) < 4:
                raise ValueError(f"{filename} does not have FLUX, ERROR and MASK")
            spectrum = {"header": hdus[0].header.copy(),
                        "flux": np.asarray(hdus[1].data).copy(),
                        "err": np.asarray(hdus[2].data).copy(),
                        "mask": np.asarray(hdus[3].data).copy()}
            if len(hdus) > 4 and hdus[4].data is not None:
                spectrum["wavelength"] = np.asarray(hdus[4].data).copy()
            if len(hdus) > 5 and hdus[5].data is not None:
                spectrum["wcoef"] = np.asarray(hdus[5].data).copy()
            spectra[chip] = spectrum
    return spectra


def uncalibrated_files(load, num, mjd=None):
    """An exposure's ap1X files, else its ap1D files (older nights).

    Returns
    -------
    list of str or None
        The a, b, c files, or None if the exposure has neither.
    """
    files = stage_ap1x_files(load, num)
    if all(os.path.exists(f) for f in files):
        return files
    files = [str(load.filename("1D", num=int(num), mjd=mjd, chip=c)) for c in CHIPS]
    if all(os.path.exists(f) for f in files):
        return files
    return None


def uncalibrated_frame(load, num, files=None):
    """HDULists (as ``ApLoad.ap1D``) of an exposure's ap1X, else its ap1D.

    Parameters
    ----------
    load : ApLoad
    num : int
    files : list of str, optional
        Read these instead (a builder's work-directory files).

    Returns
    -------
    dict or 0
        As ``ApLoad.ap1D``: 0 if the exposure has neither file.
    """
    if files is None:
        files = uncalibrated_files(load, num)
    if files is None:
        return 0
    return read_frame(files)
