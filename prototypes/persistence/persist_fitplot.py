#!/usr/bin/env python
"""Plot persist_fit.py results: measured vs model persistence, read by read.

Prototype for docs/design/persistence.md, section 7.1.

For each night (the fit night and each prediction night) and each model variant
(free tau_c, fast-capture limit, slow-capture/additive limit) this plots the median
over bins of the dark-read increments against time, data as points and models as lines,
over the window of the test sequence.  It also writes a table of the per-exposure sums
(data and each model), which is where the additivity question is read off.

Usage:
    persist_fitplot.py results/fit3_c
"""

import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = ("free", "fast", "slow", "two")
COLORS = {"free": "C0", "fast": "C3", "slow": "C2", "two": "k"}


def load(d, label, night):
    """1. One saved curve: per fit read, time (s), data and model medians."""
    f = (os.path.join(d, f"fitcurve_{label}.npz") if night == "fit"
         else os.path.join(d, f"pred_{label}_{night}.npz"))
    z = np.load(f)
    rows, t0 = z["rows"], np.asarray(z["t0"])
    t = t0[rows[:, 0]] + 10.6 * (rows[:, 1] - 1)
    return dict(t=t, D=z["D"], M=z["M"], rows=rows, names=list(z["names"]))


def main():
    d = sys.argv[1]
    summ = json.load(open(os.path.join(d, "summary.json")))
    variants = [v for v in VARIANTS if v in summ]
    nights = ["fit"] + sorted({os.path.basename(f).split("_")[2].replace(".npz", "")
                               for f in glob.glob(os.path.join(d, f"pred_{variants[0]}_*.npz"))})
    lines = []
    fig, axes = plt.subplots(len(nights), 1, figsize=(14, 4.2 * len(nights)))
    for ax, night in zip(np.atleast_1d(axes), nights):
        cur = {v: load(d, v, night) for v in variants}
        base = cur[variants[0]]
        tt = (base["t"] - base["t"].min()) / 3600.0
        # 2. data points and the three model curves
        ax.semilogy(tt, np.clip(base["D"], 0.05, None), ".", ms=2, color="0.5", label="data")
        for v in variants:
            th = "; ".join(f"tau_c={q['tau_c']:.3g} S0={q['S0']:.0f} p={q['p']:.2f}"
                           for q in summ[v]["theta"])
            ax.semilogy(tt, np.clip(cur[v]["M"], 0.05, None), "-", lw=1, color=COLORS[v],
                        label=f"{v}: {th}")
        ax.set_title(f"{night}" + (" (fit night(s))" if night == "fit" else " (prediction)"))
        ax.set_xlabel("hours since first fit read")
        ax.set_ylabel("dark increment, median over bins (ADU/read)")
        ax.set_ylim(0.05, 50)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="upper right")
        # 3. per-exposure sums
        lines.append(f"\n## {night}\n\n| exposure | nreads | data | " +
                     " | ".join(variants) + " |\n|---|---|---|" + "---|" * len(variants))
        for ie in np.unique(base["rows"][:, 0]):
            s = base["rows"][:, 0] == ie
            vals = [np.nansum(cur[v]["M"][s]) for v in variants]
            lines.append(f"| {base['names'][ie]} | {s.sum()} | {np.nansum(base['D'][s]):.0f} | " +
                         " | ".join(f"{x:.0f}" for x in vals) + " |")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fitcurves.png"), dpi=100)
    with open(os.path.join(d, "exposure_sums.md"), "w") as fh:
        fh.write("Sums over the fit reads (increments 3..nread) of the median-over-bins "
                 "dark increment (ADU).\n" + "\n".join(lines) + "\n")
    print("wrote", d)


if __name__ == "__main__":
    main()
