#!/usr/bin/env python
"""Persistence decay curves from a night of persist_reduce.py outputs.

Prototype for docs/design/persistence.md, section 7.1.

For every read of every exposure of the night, this measures the charge rate (ADU/s)
in two detector regions:
  * "super"  : the superpersistence region (PERSIST_HIGH in the old apPersist mask);
  * "normal" : pixels with no persistence flag, away from the edges.
It then labels each read with the time since the end of the last illuminated exposure
(INTERNALFLAT, QUARTZFLAT, DOMEFLAT, ARCLAMP, OBJECT) and the stimulus level of that
exposure, and writes a table plus a log-log plot of rate against time for the darks.

Steps:
  1. Load all *_inc.npz of the night and sort them by DATE-OBS.
  2. Build the region masks from apPersist (binned like the npz "binned" cubes).
  3. For each exposure, per read: median rate in each region of the binned cube.
  4. Attach the history: previous illuminated exposure, its end time and level.
  5. Write the table (npz) and the plot.

Usage:
    persist_decay.py "out/56038/apR-c-*_inc.npz" --persist cal/apPersist-c-04680019.fits \
        --out results/56038
"""

import argparse
import glob
import os
from datetime import datetime

import numpy as np
from astropy.io import fits

LIT = ("INTERNALFLAT", "QUARTZFLAT", "DOMEFLAT", "ARCLAMP", "OBJECT")


def tsec(dateobs):
    """DATE-OBS string -> seconds (POSIX)."""
    return datetime.strptime(dateobs[:23], "%Y-%m-%dT%H:%M:%S.%f").timestamp()


def common_mode(cube, persist_file):
    """Subtract, per read and per amplifier, the median increment of normal bins.

    Normal bins: no persistence flag, pixel rows 320-1280 (far from the superpersistence
    rows > 1400).  Removes the per-read offset left by the reference correction.  It also
    removes the (weak) persistence of the normal region, a few percent of the
    superpersistence signal, which biases the super-region rates slightly low.
    """
    nr, nb, _ = cube.shape
    b = 2048 // nb
    m = fits.getdata(persist_file, 0).astype(int)
    normal = (m == 0).reshape(nb, b, nb, b).mean(axis=(1, 3)) > 0.99
    rows = np.zeros(nb, bool)
    rows[320 // b:1280 // b] = True
    normal &= rows[:, None]
    w = 512 // b
    out = cube.copy()
    for a in range(4):
        cols = slice(a * w, (a + 1) * w)
        sel = normal[:, cols]
        cm = np.array([np.nanmedian(c[:, cols][sel]) for c in cube])
        out[:, :, cols] -= cm[:, None, None]
    return out


def regions(persist_file, nb):
    """1/2. Superpersistence and normal masks on the binned grid (fraction > 0.9)."""
    m = fits.getdata(persist_file, 0).astype(int)
    b = 2048 // nb
    hi = (m & 1) > 0
    none = m == 0
    edge = np.zeros_like(none)
    edge[:64, :] = edge[-64:, :] = edge[:, :64] = edge[:, -64:] = True
    fb = lambda x: x.reshape(nb, b, nb, b).mean(axis=(1, 3))
    return {"super": fb(hi) > 0.9, "normal": fb(none & ~edge) > 0.9}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files")
    p.add_argument("--persist", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. load and sort
    exps = []
    for f in glob.glob(args.files):
        d = np.load(f)
        exps.append(dict(file=f, exptype=str(d["EXPTYPE"]).strip().upper(),
                         nread=int(d["nread"]), t0=tsec(str(d["DATE_OBS"])),
                         binned=(common_mode(d["binned"], args.persist)
                                 if str(d["EXPTYPE"]).strip().upper() == "DARK" else d["binned"]), rt=float(d["readtime"])))
    exps.sort(key=lambda e: e["t0"])
    nb = exps[0]["binned"].shape[1]
    reg = regions(args.persist, nb)

    # 3./4. per-read rates and history
    rows = []
    last = None  # last illuminated exposure: (end time, level per region, name, type)
    for e in exps:
        rt = e["rt"]
        cube = e["binned"]  # (nread-1, nb, nb), increments for reads 2..nread
        rate = {r: np.array([np.nanmedian(c[reg[r]]) for c in cube]) / rt for r in reg}
        tread = e["t0"] + rt * np.arange(2, e["nread"] + 1)
        for i in range(len(tread)):
            rows.append((os.path.basename(e["file"]), e["exptype"], i + 2, tread[i],
                         rate["super"][i], rate["normal"][i],
                         tread[i] - last[0] if last else np.nan,
                         last[1]["super"] if last else np.nan,
                         last[1]["normal"] if last else np.nan,
                         last[2] if last else ""))
        if e["exptype"] in LIT:
            level = {r: float(np.nansum(np.nanmedian(cube[:, reg[r]], axis=1))) for r in reg}
            last = (e["t0"] + rt * e["nread"], level, os.path.basename(e["file"]), e["exptype"])

    dt = np.dtype([("file", "U40"), ("exptype", "U16"), ("read", int), ("t", float),
                   ("rate_super", float), ("rate_normal", float), ("tsince", float),
                   ("stim_super", float), ("stim_normal", float), ("stimfile", "U40")])
    tab = np.array(rows, dtype=dt)
    np.save(os.path.join(args.out, "decay_table.npy"), tab)

    # 5. plot: rate vs time since stimulus, darks only, one colour per stimulus
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    darks = tab[(tab["exptype"] == "DARK") & np.isfinite(tab["tsince"])]
    stims = list(dict.fromkeys(darks["stimfile"]))
    cmap = plt.get_cmap("viridis", max(len(stims), 2))
    for ax, r in zip(axes, ("super", "normal")):
        for j, s in enumerate(stims):
            sel = darks["stimfile"] == s
            y = darks["rate_" + r][sel]
            ax.loglog(darks["tsince"][sel], np.clip(y, 1e-3, None), ".", ms=3, color=cmap(j),
                      label=f"{s[6:14]} level {darks['stim_' + r][sel][0]:.0f}")
        ax.set_xlabel("time since end of stimulus (s)")
        ax.set_ylabel("rate (ADU/s), median of region")
        ax.set_title(f"{r} region")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "decay.png"), dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
