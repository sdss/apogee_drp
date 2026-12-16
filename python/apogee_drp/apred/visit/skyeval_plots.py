"""Plots and tables from :mod:`.skyeval` result files.

    python -m apogee_drp.apred.visit.skyeval_plots out_dir run1.npy [run2.npy ...]
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHIPS = "abc"
KEY = ["production", "empirical_mean", "empirical_all_lsq", "empirical_row5_all", "empirical_row10_all",
       "empirical_row20_all", "emp10_resampcorr", "emp10_lsfcorr", "lsf_mean_selfall", "lsf_nowidth_self"]
LABEL = {
    "production": "production (nearest 5, line scale)",
    "empirical_mean": "mean of all skies, no scale",
    "empirical_all_lsq": "mean of all skies, LSQ scale",
    "empirical_row5_all": "5 nearest rows, LSQ scale",
    "empirical_row10_all": "10 nearest rows, LSQ scale",
    "empirical_row20_all": "20 nearest rows, LSQ scale",
    "emp10_resampcorr": "10 rows + resampling corr.",
    "emp10_lsfcorr": "10 rows + apLSF corr.",
    "lsf_mean_selfall": "apLSF line model (x width)",
    "lsf_nowidth_self": "apLSF line model (raw width)",
}


def load(f):
    return np.load(f, allow_pickle=True).item()


def table(res, *, kind="real", star=0):
    """Median over layouts of the per-layout medians, per method and chip."""
    rows = {}
    for e in res["results"]:
        if e.get("star", 0) != star:
            continue
        if kind == "real" and not e["layout"].startswith("real"):
            continue
        if kind != "real" and not e["layout"].startswith(kind):
            continue
        rows.setdefault(e["method"], []).append(e["summary"])
    out = {}
    for m, ss in rows.items():
        out[m] = {ch: {k: float(np.median([s[ch][k] for s in ss])) for k in ss[0][ch]} for ch in CHIPS}
        out[m]["n"] = len(ss)
    return out


def markdown_table(tab, metric, fmt="{:.4f}", scale=1.0):
    lines = ["| method | a | b | c |", "|---|---|---|---|"]
    for m in KEY:
        if m in tab:
            lines.append(f"| {LABEL.get(m, m)} | " + " | ".join(fmt.format(scale * tab[m][ch][metric]) for ch in CHIPS) + " |")
    return "\n".join(lines)


def plot_methods(results, names, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    for ir, (metric, ylab) in enumerate([("line_frac", "line residual / line flux (RMS)"),
                                         ("line_chi", "line residual / noise (RMS)")]):
        for c, ch in enumerate(CHIPS):
            ax = axes[ir, c]
            for k, (res, nm) in enumerate(zip(results, names)):
                tab = table(res)
                ms = [m for m in KEY if m in tab]
                y = [tab[m][ch][metric] for m in ms]
                ax.plot(np.arange(len(ms)) + 0.12 * k, y, "o", label=nm)
            ax.set_xticks(np.arange(len(ms)))
            ax.set_xticklabels([LABEL[m] for m in ms], rotation=70, ha="right", fontsize=7)
            ax.set_title(f"chip {ch}")
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel(ylab)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_nsky(res, out, title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for m in ["production", "empirical_all_lsq", "empirical_row10_all", "emp10_lsfcorr"]:
        for c, ch in enumerate(CHIPS):
            xs, ys = [], []
            for n in (15, 35, 70):
                tab = table(res, kind=f"rand{n}_")
                if m in tab:
                    xs.append(n); ys.append(tab[m][ch]["line_frac"])
            axes[c].plot(xs, ys, "o-", label=LABEL[m])
            axes[c].set_title(f"{title} chip {ch}"); axes[c].set_xlabel("number of sky fibers")
            axes[c].grid(alpha=0.3)
    axes[0].set_ylabel("line residual / line flux")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_resid_images(res, layout, methods, out, chip=1):
    ents = {e["method"]: e for e in res["results"] if e["layout"] == layout and "zresid" in e and e.get("star", 0) == 0}
    methods = [m for m in methods if m in ents]
    if not methods:
        return
    fig, axes = plt.subplots(len(methods), 1, figsize=(14, 3.2 * len(methods)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        e = ents[m]
        z = e["zresid"][chip]
        im = ax.imshow(z, aspect="auto", vmin=-5, vmax=5, cmap="RdBu_r", interpolation="nearest",
                       extent=[0, z.shape[1], len(e["targets"]), 0])
        ax.set_title(f"{LABEL[m]}: residual/err, chip {CHIPS[chip]}, layout {layout} "
                     f"({len(e['targets'])} targets, sorted by row)")
        ax.set_ylabel("target index")
    axes[-1].set_xlabel("pixel")
    fig.colorbar(im, ax=list(axes), shrink=0.6)
    fig.savefig(out, dpi=100); plt.close(fig)


def plot_per_line(res, out, title, methods=("production", "empirical_row10_all", "emp10_lsfcorr")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for c, ch in enumerate(CHIPS):
        lw = res["line_wave"][c]
        for m in methods:
            v = [e["per_line"][c] for e in res["results"] if e["method"] == m and e["layout"].startswith("real") and e.get("star", 0) == 0]
            if not v:
                continue
            v = np.concatenate(v, axis=0)
            axes[c].plot(lw, np.nanmedian(np.abs(v), axis=0), ".", label=LABEL[m])
        axes[c].set_title(f"{title} chip {ch}"); axes[c].set_xlabel("wavelength (A)")
        axes[c].set_yscale("log"); axes[c].grid(alpha=0.3)
    axes[0].set_ylabel("median |integrated line residual| / line flux")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_vs_row(res, out, title, methods=("production", "empirical_row10_all", "emp10_lsfcorr")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for c, ch in enumerate(CHIPS):
        for m in methods:
            r, v = [], []
            for e in res["results"]:
                if e["method"] == m and e["layout"].startswith("real") and e.get("star", 0) == 0:
                    r.append(e["targets"]); v.append(e["line_frac"][c])
            if not r:
                continue
            r = np.concatenate(r); v = np.concatenate(v)
            bins = np.arange(0, 301, 20)
            idx = np.digitize(r, bins)
            med = [np.nanmedian(v[idx == i]) if np.any(idx == i) else np.nan for i in range(1, len(bins))]
            axes[c].plot(bins[:-1] + 10, med, "o-", label=LABEL[m])
        axes[c].set_title(f"{title} chip {ch}"); axes[c].set_xlabel("detector row (300 - fiberid)")
        axes[c].grid(alpha=0.3)
    axes[0].set_ylabel("median line residual / line flux")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_continuum(res, out, title, methods=("production", "empirical_all_lsq", "empirical_row10_all")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for c, ch in enumerate(CHIPS):
        for m in methods:
            v = [e["cont_frac"][c] for e in res["results"] if e["method"] == m and e["layout"].startswith("real") and e.get("star", 0) == 0]
            if not v:
                continue
            v = np.concatenate(v, axis=0)
            x = (np.arange(v.shape[1]) + 0.5) * 2048 / v.shape[1]
            axes[c].plot(x, np.nanmedian(v, axis=0), "o-", label=LABEL[m] + " (median)")
            axes[c].plot(x, np.nanpercentile(np.abs(v), 84, axis=0), "--", color=axes[c].lines[-1].get_color(), alpha=0.6)
        axes[c].axhline(0, color="k", lw=0.5)
        axes[c].set_title(f"{title} chip {ch}"); axes[c].set_xlabel("pixel")
        axes[c].grid(alpha=0.3)
    axes[0].set_ylabel("continuum residual / continuum (dashed: 84% |.|)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_star(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    methods = sorted({e["method"] for e in res["results"]}, key=lambda m: KEY.index(m) if m in KEY else 99)
    factors = sorted({e.get("star", 0) for e in res["results"]})
    for c, ch in enumerate(CHIPS):
        for m in methods:
            y = [table(res, star=f)[m][ch]["line_frac"] for f in factors]
            axes[c].plot(factors, y, "o-", label=LABEL.get(m, m))
        axes[c].set_xscale("symlog", linthresh=1); axes[c].set_title(f"star injection, chip {ch}")
        axes[c].set_xlabel("star continuum / sky continuum"); axes[c].grid(alpha=0.3)
    axes[0].set_ylabel("line residual / line flux")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def main(argv=None):
    argv = argv or sys.argv[1:]
    outdir, files = argv[0], argv[1:]
    os.makedirs(outdir, exist_ok=True)
    res = {os.path.basename(f).replace(".npy", ""): load(f) for f in files}
    main_runs = {k: v for k, v in res.items() if "star" not in k}
    plot_methods(list(main_runs.values()), list(main_runs), f"{outdir}/methods.png")
    for k, r in main_runs.items():
        if any(e["layout"].startswith("rand15") for e in r["results"]):
            plot_nsky(r, f"{outdir}/nsky_{k}.png", k)
        plot_per_line(r, f"{outdir}/perline_{k}.png", k)
        plot_vs_row(r, f"{outdir}/vsrow_{k}.png", k)
        plot_continuum(r, f"{outdir}/continuum_{k}.png", k)
        layouts = [e["layout"] for e in r["results"] if "zresid" in e]
        if layouts:
            lay = layouts[0]
            plot_resid_images(r, lay, ["production", "empirical_row10_all", "emp10_lsfcorr"],
                              f"{outdir}/resid_{k}.png")
        with open(f"{outdir}/tables_{k}.md", "w") as fh:
            for kind in ["real", "rand15_", "rand35_", "rand70_"]:
                tab = table(r, kind=kind)
                if not tab:
                    continue
                n = next(iter(tab.values()))["n"]
                fh.write(f"\n### {k}: layouts {kind} ({n} layouts)\n\n")
                for metric, desc in [("line_frac", "line residual RMS / line flux RMS"),
                                     ("line_chi", "line residual RMS / noise"),
                                     ("cont_chi", "continuum residual RMS / noise"),
                                     ("cont_frac", "|binned continuum residual| / continuum"),
                                     ("per_line_abs", "|integrated residual| / line flux, per line")]:
                    fh.write(f"\n{desc} (`{metric}`), median:\n\n" + markdown_table(tab, metric) + "\n")
    for k, r in res.items():
        if "star" in k:
            plot_star(r, f"{outdir}/star_{k}.png")
            with open(f"{outdir}/tables_{k}.md", "w") as fh:
                for f in sorted({e.get("star", 0) for e in r["results"]}):
                    fh.write(f"\n### star factor {f}\n\n" + markdown_table(table(r, star=f), "line_frac") + "\n")


if __name__ == "__main__":
    main()
