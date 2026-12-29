#!/usr/bin/env python
"""Chip b: persistence per unit fluence after dome flats vs after internal flats.

Prototype for docs/design/persistence.md, section 7.2 (chip b dome-flat response).

The per-pixel trap model fit to chip b predicts the dark after the morning internal flats
to the noise, but under-predicts the dark after the night's last dome flats.  This
measures, without a model, how much persistence each stimulus leaves per pixel as a
function of that pixel's fluence:
  * dome:     P = (first morning 60-read dark) - (third morning 60-read dark), against
              the summed fluence of the dome flats taken just before (same field block);
  * internal: P = (30-read dark after the 3 internal flats) - (30-read dark before them),
              against the summed fluence of the 3 internal flats.
Pixels: the strong-persistence region (dark after internal flats minus before > --strong
ADU in the 10-night median map), so the intrinsic trap density is roughly uniform.

Steps:
  1. Per night: find the darks and the stimuli (persist_bmap.find, plus the dome flats
     right before the morning darks).
  2. Per pixel: fluence and P; the per-amplifier median of normal pixels removed from P.
  3. Bin by fluence (log bins), median P and P/fluence per bin; both stimuli; all nights.
  4. Write domediag.md.
"""

import argparse
import glob
import os

import numpy as np
from astropy.io import fits

from persist_bmap import charge, find, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--night", action="append", required=True)
    ap.add_argument("--maps", required=True, help="persist_bmap maps.fits (10-night medians)")
    ap.add_argument("--normal", required=True, help="normal-pixel image (apNormal-b-sdss5.fits)")
    ap.add_argument("--strong", type=float, default=150.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = fits.open(a.maps)
    strong = (h["MORNING_I"].data - h["MORNING_Q"].data) > a.strong
    normal = fits.getdata(a.normal) > 0
    edges = np.array([30, 100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000], float)
    acc = {k: [[] for _ in range(len(edges) - 1)] for k in ("dome", "internal")}
    lines = ["| night | dome flats before D1 (reads) | gap last dome flat -> D1 (min) |", "|---|---|---|"]
    for pat in a.night:
        night = os.path.basename(os.path.dirname(pat))
        exps = sorted((info(f) for f in glob.glob(pat)), key=lambda e: e["t0"])
        dk = find(exps)
        if "morning_D1" in dk:
            k = exps.index(dk["morning_D1"])
            domes = []
            j = k - 1
            while j >= 0 and exps[j]["typ"] == "DOMEFLAT":
                domes.append(exps[j])
                j -= 1
            if domes:
                flu = sum(np.load(e["f"])["total"].astype(np.float32) for e in domes)
                P = charge(dk["morning_D1"]["f"], normal) - charge(dk["morning_D3"]["f"], normal)
                gap = (dk["morning_D1"]["t0"] - (domes[0]["t0"] + domes[0]["dt"] * domes[0]["nread"])) / 60
                lines.append(f"| {night} | {len(domes)} x {domes[0]['nread']} | {gap:.1f} |")
                for i in range(len(edges) - 1):
                    s = strong & (flu >= edges[i]) & (flu < edges[i + 1]) & np.isfinite(P)
                    if s.sum() > 50:
                        acc["dome"][i].append((np.median(flu[s]), np.median(P[s]), int(s.sum())))
        if "morning_I" in dk and "morning_Q" in dk and "morning_Iflat" in dk:
            k = exps.index(dk["morning_Iflat"])
            flats = [e for e in exps[k - 2:k + 1] if e["typ"] == "INTERNALFLAT"]
            flu = sum(np.load(e["f"])["total"].astype(np.float32) for e in flats)
            P = charge(dk["morning_I"]["f"], normal) - charge(dk["morning_Q"]["f"], normal)
            for i in range(len(edges) - 1):
                s = strong & (flu >= edges[i]) & (flu < edges[i + 1]) & np.isfinite(P)
                if s.sum() > 50:
                    acc["internal"][i].append((np.median(flu[s]), np.median(P[s]), int(s.sum())))
        print(night, flush=True)
    out = ["Strong-persistence pixels (internal-flat persistence map > %g ADU). Per fluence bin: "
           "median over nights of the per-night median fluence and persistence P; npix summed.\n" % a.strong,
           "dome: P = first minus third morning 60-read dark (the first ~10 min after the dome flats); "
           "internal: P = 30-read dark after the 3 internal flats minus the one before.\n",
           "| stimulus | fluence bin (ADU) | nights | npix | fluence | P (ADU) | P / fluence (%) |",
           "|---|---|---|---|---|---|---|"]
    for k, bins in acc.items():
        for i, b in enumerate(bins):
            if b:
                b = np.array(b)
                f, p = np.median(b[:, 0]), np.median(b[:, 1])
                out.append(f"| {k} | {edges[i]:.0f}-{edges[i + 1]:.0f} | {len(b)} | {int(b[:, 2].sum())} | "
                           f"{f:.0f} | {p:.1f} | {100 * p / f:.2f} |")
    open(os.path.join(a.out, "domediag.md"), "w").write("\n".join(lines) + "\n\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    main()
