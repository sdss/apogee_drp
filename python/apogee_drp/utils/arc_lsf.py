"""Width updates of a reference LSF from arc-lamp exposures.

For data without FPI exposures (before the FPI was installed), the arc lamps
taken every night are the regular calibration source. Arc lines, like FPI
peaks, are too sparse and blended to refit the whole LSF shape on their own.
Instead the reference LSF (an airglow or joint airglow+FPI fit) keeps its shape
and only a smooth multiplicative width scale s(X) is fitted to the arc lines,
as :func:`~apogee_drp.utils.joint_lsf.fit_fpi_width_update` does for FPI peaks.

Unlike FPI peaks, arc lines have no instrumental intrinsic profile to remove;
hollow-cathode thermal widths (about 0.3 km/s FWHM for U/Th, about 1 km/s for
Ar/Ne) are small next to the ~10 km/s LSF and nearly constant, so they cancel
in relative width changes. All species are used by default: on real APO data
(Dec 2026 tests) U/Th-only fits were unstable (chip c scales off by 6-11%,
night to night), probably from unlisted blends in the dense uranium spectrum,
while including the bright, cleaner Ar/Ne lines tracked the airglow width.
"""
import os
import re
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table

from .calibration_lsf import LineWindows, evaluate_held_out, load_calibration_windows
from .pixel_lsf import NativePixelLSF, pixel_line_windows
from .joint_lsf import fit_width_scale

ARC_LISTS = {"UNE": "UNe.vac.apogee", "THARNE": "tharne.lines.vac.apogee"}
HEAVY_SPECIES = ("U", "Th")
ALL_SPECIES = ("U", "Th", "Ar", "Ne")


def arc_lamp(path):
    """'UNE' or 'THARNE' from an ap1D/ap2D primary header, as the DRP wavecal does."""
    header = fits.getheader(path)
    if header.get("LAMPUNE"):
        return "UNE"
    if header.get("LAMPTHAR"):
        return "THARNE"
    raise ValueError(f"{path} is not a UNe or ThArNe exposure")


def _arc_list_path(lamp):
    roots = [Path(__file__).resolve().parents[3]]
    if os.environ.get("APOGEE_DRP_DIR"):
        roots.insert(0, Path(os.environ["APOGEE_DRP_DIR"]))
    for root in roots:
        path = root / "data/arclines" / ARC_LISTS[lamp]
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot locate {ARC_LISTS[lamp]}; supply the catalog")


def arc_line_catalog(lamp, *, table=None):
    """The full lamp line list in the form load_calibration_windows reads.

    Every listed line (any species, used or not) is kept with USELSF=1, so the
    window loader can reject lines with close neighbors and mask the cores of
    other lines inside each window. Which lines are fitted is chosen afterwards
    by :func:`select_arc_ids`. ID, WAVE, NAME, FLUX and USEWAVE are carried over.
    """
    if table is None:
        table = Table.read(_arc_list_path(lamp), format="ascii.commented_header")
    out = Table()
    out["ID"] = np.arange(len(table))
    out["WAVE"] = np.asarray(table["WAVE"], float)
    out["NAME"] = np.asarray(table["NAME"]).astype(str)
    out["FLUX"] = np.asarray(table["FLUX"], float)
    out["USEWAVE"] = np.asarray(table["USEWAVE"], int)
    out["USELSF"] = 1
    out["DOUBLET"] = 0
    out["DBL_WSEP"] = 0.0
    return out


def select_arc_ids(catalog, species=ALL_SPECIES, require_usewave=True):
    """Catalog IDs of lines to fit: chosen species, optionally USEWAVE==1."""
    # Element symbol followed by an optional ionization stage: UI, UII, ThI, Ar ...
    pattern = re.compile("(" + "|".join(re.escape(s) for s in species) + ")[IVX]*")
    names = np.asarray(catalog["NAME"]).astype(str)
    use = np.array([pattern.fullmatch(n) is not None for n in names], bool)
    if require_usewave:
        use &= np.asarray(catalog["USEWAVE"]) == 1
    return set(np.asarray(catalog["ID"])[use].tolist())


def loader_catalog(catalog, fit_ids, *, neighbor_flux_ratio=0.1, radius_angstrom=3.0):
    """The lines the window loader should know about.

    The loader rejects a line with any catalog neighbor closer than 6 pixels
    and masks other cataloged cores in its window. Lamp lists include many
    faint lines that do not matter next to a bright fitted line, so a listed
    line is dropped if it is fainter than neighbor_flux_ratio times every
    fitted line within radius_angstrom. Lines with unknown flux are kept.
    """
    wave = np.asarray(catalog["WAVE"], float)
    flux = np.asarray(catalog["FLUX"], float)
    fit = np.isin(np.asarray(catalog["ID"]), list(fit_ids))
    keep = fit.copy()
    for j in np.flatnonzero(~fit):
        near = fit & (np.abs(wave - wave[j]) < radius_angstrom)
        if not near.any() or not np.isfinite(flux[j]):
            keep[j] = True
            continue
        keep[j] = np.any(flux[j] >= neighbor_flux_ratio * flux[near])
    return catalog[keep]


def concat_line_windows(parts):
    """Concatenate LineWindows (provenance of the first)."""
    names = [n for n in LineWindows.__dataclass_fields__ if n != "provenance"]
    return LineWindows(
        **{n: np.concatenate([getattr(p, n) for p in parts]) for n in names},
        provenance=dict(parts[0].provenance, parts=[p.provenance for p in parts]),
    )


def load_arc_windows(
    reference,
    arc_exposures,
    *,
    fiber,
    species=ALL_SPECIES,
    halfwidth=16,
    min_snr=10.0,
    neighbor_flux_ratio=0.1,
    lamps=None,
    catalogs=None,
    wavelength_files=None,
):
    """Arc line windows of one fiber from one or more arc exposures (both lamps allowed).

    Each exposure is three ap1D files with wavelength HDUs. Positions are in the
    reference's native pixel coordinate (its chip offsets). Every fourth line
    on each chip, per exposure, is held out (train False) for validation.
    lamps/catalogs override header detection and the DRP line lists.
    Arc ap1D files normally have no wavelength HDU; wavelength_files gives the
    wavelengths to use: three files for all exposures (ap1D files of the same
    night, e.g. an FPI or science exposure), or one triplet per exposure (e.g.
    each arc's own apWave solution). apWave files are read from their
    WAVELENGTH extension.
    """
    if not isinstance(reference, NativePixelLSF):
        raise TypeError("reference must be a NativePixelLSF")
    per_exposure = wavelength_files is not None and isinstance(wavelength_files[0], (list, tuple))
    if per_exposure and len(wavelength_files) != len(arc_exposures):
        raise ValueError("Give one wavelength triplet per arc exposure")
    parts = []
    for k, files in enumerate(arc_exposures):
        waves = wavelength_files[k] if per_exposure else wavelength_files
        lamp = lamps[k] if lamps is not None else arc_lamp(files[0])
        catalog = arc_line_catalog(
            lamp, table=None if catalogs is None else catalogs.get(lamp)
        )
        fit_ids = select_arc_ids(catalog, species)
        windows = load_calibration_windows(
            files,
            None,
            fiber=fiber,
            line_catalog=loader_catalog(
                catalog, fit_ids, neighbor_flux_ratio=neighbor_flux_ratio
            ),
            halfwidth=halfwidth,
            min_snr=min_snr,
            min_lines_per_chip=0,
            wavelength_files=waves,
        )
        windows, _, _ = pixel_line_windows(
            windows,
            files if waves is None else waves,
            fiber,
            chip_offsets=reference.chip_offsets,
        )
        keep = np.isin(windows.ids, list(fit_ids))
        windows = windows.select(keep)
        windows.provenance = dict(windows.provenance, lamp=lamp, files=[str(f) for f in files])
        if len(windows.centers):
            parts.append(windows)
    if not parts:
        raise ValueError("No usable arc lines")
    return concat_line_windows(parts)


def fit_arc_width_update(
    reference,
    arc_exposures,
    *,
    fiber,
    scale_degree=0,
    scale_mode="chip_additive",
    scale_wing=True,
    species=ALL_SPECIES,
    halfwidth=16,
    min_snr=10.0,
    neighbor_flux_ratio=0.1,
    max_nfev=60,
    lamps=None,
    catalogs=None,
    wavelength_files=None,
):
    """Update a reference LSF's width from arc-lamp lines, keeping its shape.

    Fits the width update (by default an additive constant per chip on sigma;
    see :func:`~apogee_drp.utils.joint_lsf.fit_width_scale`) to the
    training arc lines of all given exposures together; the held-out arc lines
    score the updated and the reference LSF (diagnostics['arc_validation'] and
    ['arc_validation_reference']).

    Returns the updated LSF (a ChipAdjustedLSF by default; a NativePixelLSF for
    scale_mode="global") and the arc windows used.
    """
    lines = load_arc_windows(
        reference,
        arc_exposures,
        fiber=fiber,
        species=species,
        halfwidth=halfwidth,
        min_snr=min_snr,
        neighbor_flux_ratio=neighbor_flux_ratio,
        lamps=lamps,
        catalogs=catalogs,
        wavelength_files=wavelength_files,
    )
    updated, info, _ = fit_width_scale(
        reference,
        lines,
        scale_degree=scale_degree,
        scale_mode=scale_mode,
        scale_wing=scale_wing,
        max_nfev=max_nfev,
    )
    info.update(
        species=list(species),
        lamps=[p["lamp"] for p in lines.provenance["parts"]],
        reference_quality=reference.diagnostics.get("joint_fpi", {}).get("quality"),
    )
    updated.diagnostics = dict(
        coordinate="native_pixel",
        chip_offsets=np.asarray(reference.chip_offsets).tolist(),
        npix=reference.npix,
        arc_width_update=info,
        arc_validation=evaluate_held_out(updated, lines)[0],
        arc_validation_reference=evaluate_held_out(reference, lines)[0],
    )
    return updated, lines
