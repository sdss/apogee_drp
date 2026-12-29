#!/usr/bin/env python
"""Reduce one APOGEE raw ramp (apR .apz) to read-by-read increments for persistence study.

Prototype for docs/design/persistence.md, section 7.1.  It is not pipeline code.

Persistence shows up as charge that keeps arriving after a bright exposure, with a rate
that decays with time.  To measure that decay we need the charge collected in each read
interval, not just the ramp slope.  This script turns one raw exposure into:

* ``blocks``   : per pixel, the charge collected in log-spaced blocks of reads
                 (read-interval edges in ``block_edges``).  This keeps the whole decay
                 curve at full resolution (10 s to ~30 min) in a few images.
* ``total``    : per pixel, the charge collected from read 1 to the last read.
* ``satread``  : per pixel, the first read whose increment collapses (saturation), or
                 0 if the pixel never saturates.  Only meaningful for illuminated frames.
* ``binned``   : the increment of every read, averaged in ``bin`` x ``bin`` boxes.
* header values: EXPTYPE, NREAD, DATE-OBS, EXPTIME, plus the read time.

Units are ADU.  No linearity correction (off by decision), no flat field, no
cosmic-ray repair: CR hits are one-read outliers and are rejected later in the fit.

Raw APZ layout (as legacy/mjdcube.py reads it): HDU1 is the average read difference,
HDU2 is read 1, and HDU n+1 (n >= 2) is (read n - read n-1) minus that average.

Usage:
    persist_reduce.py apR-c-04760002.apz outdir --dark apDark-c-12910009.fits \
        --darkrate apDarkRate-c-12910009.fits --bpm apBPM-c-12910009.fits
"""

import argparse
import os

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

READTIME = 10.6  # s per read
AMP_WIDTH = 512  # columns per amplifier (4 amplifiers)


def ref_correct(full):
    """Reference correction of one read increment, as ap3d.reference_correct does it.

    ``full`` is the (2048, 2560) increment including the reference output (columns
    2048-2559).  Returns the corrected (2048, 2048) science increment.

    1. Reference output: median-filter it 3x3 and subtract it from each amplifier,
       mirrored for amplifiers 2 and 4 (IDL aprefcorr_sub).  This removes the common
       pickup pattern that the reference pixels alone cannot.
    2. Vertical: per amplifier, a linear ramp in y between the means of the bottom
       (rows 2-3) and top (rows 2045-2046) reference rows.
    3. Horizontal: per row, the smaller of the left/right reference-column means,
       median-filtered over 7 rows, mirrored for amplifiers 2 and 4.
    """
    inc = full[:, :2048].astype(np.float32)
    # 1. reference output
    ref = median_filter(full[:, 2048:2560].astype(np.float32), size=3, mode="nearest")
    inc[:, 0:512] -= ref
    inc[:, 512:1024] -= ref[:, ::-1]
    inc[:, 1024:1536] -= ref
    inc[:, 1536:2048] -= ref[:, ::-1]
    # 2. vertical
    yfrac = (np.arange(2048, dtype=np.float32) / 2048.0)[:, None]
    for a in range(4):
        sl = slice(a * AMP_WIDTH, (a + 1) * AMP_WIDTH)
        rlo = np.nanmean(inc[2:4, sl])
        rhi = np.nanmean(inc[2045:2047, sl])
        inc[:, sl] -= rlo * (1 - yfrac) + rhi * yfrac
    # 3. horizontal
    clo = median_filter(np.nanmean(inc[:, 1:4], axis=1), size=7, mode="nearest")
    chi = median_filter(np.nanmean(inc[:, 2044:2047], axis=1), size=7, mode="nearest")
    bias = np.repeat(np.minimum(clo, chi)[:, None], 2048, axis=1)
    inc -= bias
    return inc


def block_edges(nread):
    """Read-interval block edges, log spaced: increments 2,3,4-5,6-9,10-17,...

    Increment n is the charge between read n-1 and read n (n = 2..nread).
    Returns edges e such that block b covers increments e[b] <= n < e[b+1].
    """
    edges = [2, 3, 4, 6, 10, 18, 34, 66, 130, 258, 514]
    edges = [e for e in edges if e <= nread]
    if edges[-1] != nread + 1:
        edges.append(nread + 1)
    return np.array(edges)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("apz")
    p.add_argument("outdir")
    p.add_argument("--dark", help="apDark cube (cumulative dark per read)")
    p.add_argument("--darkrate", help="apDarkRate image (dark per read), used past the cube")
    p.add_argument("--bpm", help="apBPM; flagged pixels become NaN")
    p.add_argument("--bin", type=int, default=8)
    args = p.parse_args()
    out = os.path.join(args.outdir, os.path.basename(args.apz).replace(".apz", "_inc.npz"))
    if os.path.exists(out):  # restartable on the preemptible partition
        print("exists", out)
        return

    # 1. Open the ramp and read the header values we need.
    h = fits.open(args.apz, do_not_scale_image_data=True, uint=True)
    head = h[1].header  # the APZ primary header is empty; the keywords are in HDU1
    nread = len(h) - 2
    avg = h[1].data.astype(np.int32)
    info = {k: head.get(k) for k in ("EXPTYPE", "NREAD", "DATE-OBS", "EXPTIME")}

    # 2. Dark increments per read: from the apDark cube where it has reads, else the rate.
    dark_cube = fits.getdata(args.dark, 1) if args.dark else None
    dark_rate = fits.getdata(args.darkrate, 0) if args.darkrate else None

    def dark_inc(n):
        if dark_cube is not None and n - 1 < dark_cube.shape[0]:
            return dark_cube[n - 1] - dark_cube[n - 2]
        if dark_rate is not None:
            return dark_rate
        return 0.0

    bad = None
    if args.bpm:
        bad = fits.getdata(args.bpm, 0) > 0

    # 3. Loop over read increments n = 2..nread.
    edges = block_edges(nread)
    blocks = np.zeros((len(edges) - 1, 2048, 2048), np.float32)
    total = np.zeros((2048, 2048), np.float32)
    first = None  # mean of the first 2 increments, for the saturation test
    satread = np.zeros((2048, 2048), np.int16)
    b = args.bin
    binned = np.zeros((nread - 1, 2048 // b, 2048 // b), np.float32)
    for n in range(2, nread + 1):
        inc = ref_correct(h[n + 1].data.astype(np.int32) + avg)
        inc -= dark_inc(n)
        if bad is not None:
            inc[bad] = np.nan
        # 3a. accumulate into the log-spaced block it belongs to
        k = np.searchsorted(edges, n, side="right") - 1
        blocks[k] += inc
        total += inc
        # 3b. saturation: increment falls below 20% of the first increments
        if n <= 3:
            first = inc if first is None else 0.5 * (first + inc)
        else:
            newly = (satread == 0) & (first > 200) & (inc < 0.2 * first)
            satread[newly] = n
        # 3c. binned increment image
        binned[n - 2] = np.nanmean(inc.reshape(2048 // b, b, 2048 // b, b), axis=(1, 3))

    # 4. Write everything to one compressed npz.
    os.makedirs(args.outdir, exist_ok=True)
    tmp = out + ".part.npz"  # written whole, then renamed, so a preempted job leaves no half file
    np.savez_compressed(tmp, blocks=blocks, block_edges=edges, total=total, satread=satread,
                        binned=binned, nread=nread, readtime=READTIME,
                        **{k.replace("-", "_"): str(v) for k, v in info.items()})
    os.replace(tmp, out)
    print(out, info)


if __name__ == "__main__":
    main()
