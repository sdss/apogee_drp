#!/usr/bin/env python
"""Chip b: data vs per-pixel model for the morning darks, by dome-flat fluence.

Prototype for docs/design/persistence.md, section 7.2 (chip b dome-flat response).
Reads the darks_<night>.npz that persist_pixfit.py writes for each held-out night and,
for the strong-persistence pixels, prints the median data / model of the three morning
60-read darks after the night's last dome flats and of the dark after the internal flats,
for pixels with little dome light (< 300 ADU) and much (4000-8000 ADU), plus the robust
scatter over pixels before and after the model.

Usage: persist_domecmp.py [--nights 59740,59980] results/pix_b_two_f [results/pix_b_two_fn ...]
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from astropy.io import fits

from persist_bmap import find, info

h = fits.open("results/bmap_b5/maps.fits")
strongmap = h["MORNING_I"].data - h["MORNING_Q"].data
rr = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))
args = sys.argv[1:]
nights = ["59740", "59980", "60620", "60300"]
if args and args[0] == "--nights":
    nights, args = args[1].split(","), args[2:]
score = {}
for night in nights:
    exps = sorted((info(f) for f in glob.glob(f"out5/{night}/apR-b-*_inc.npz")), key=lambda e: e["t0"])
    dk = find(exps)
    k = exps.index(dk["morning_D1"])
    domes, j = [], k - 1
    while exps[j]["typ"] == "DOMEFLAT":
        domes.append(exps[j])
        j -= 1
    gap = (exps[k]["t0"] - (domes[0]["t0"] + domes[0]["dt"] * domes[0]["nread"])) / 60
    flu_full = sum(np.load(e["f"])["total"].astype(np.float32) for e in domes)
    for run in args:
        if not os.path.exists(f"{run}/darks_{night}.npz"):
            continue
        z = np.load(f"{run}/darks_{night}.npz")
        names = list(z["names"])
        flu = flu_full[z["yy"], z["xx"]]
        st = strongmap[z["yy"], z["xx"]] > 150
        out = []
        sc = score.setdefault(run.split("/")[-1], [])
        for lab in ("morning_D1", "morning_D2", "morning_D3", "morning_I"):
            i = names.index(dk[lab]["f"].split("/")[-1][:14])
            d, m = z["data"][i], z["model"][i]
            s0 = st & (flu < 300) & np.isfinite(d)
            s1 = st & (flu >= 4000) & (flu < 8000) & np.isfinite(d)
            if lab != "morning_I":
                sc.append((np.median(d[s1]) - np.median(m[s1]), rr((d - m)[s1])))
            out.append(f"{lab[8:]}: lo {np.median(d[s0]):.1f}/{np.median(m[s0]):.1f} hi {np.median(d[s1]):.1f}/"
                       f"{np.median(m[s1]):.1f} rms {rr(d[st]):.0f}->{rr((d - m)[st]):.0f}")
        print(night, f"gap {gap:.0f}m", run.split("/")[-1], " | ".join(out), flush=True)
# Score per run: over all nights and the three morning darks, the rms of the median
# data - model offset in the strong dome-lit pixels, and the median per-pixel residual scatter.
for run, sc in score.items():
    a = np.array(sc)
    print(f"SCORE {run}: median offset rms {np.sqrt(np.mean(a[:, 0] ** 2)):.1f} ADU, "
          f"pixel scatter {np.median(a[:, 1]):.1f} ADU ({len(a)} darks)")
