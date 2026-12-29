#!/usr/bin/env python
"""Chip b (green) persistence maps and amplitudes from SDSS-V APO calibration blocks.

Prototype for docs/design/persistence.md, section 7.2 (chip b in SDSS-V).

Every SDSS-V APO night has the same calibration blocks:
  evening: 60-read dark -> 10-read quartz -> 4 arcs -> 60-read dark -> arc
  morning: 3 x 60-read darks -> 3 quartz -> 4 arcs -> 30-read dark -> 3 internal flats
           -> 30-read dark -> arc
During the night, 5-read dome flats are taken for each field between science exposures.
These darks measure chip b's persistence without any model:
  * "morning I"  : the 30-read dark right after the 3 internal flats (strongest, whole chip);
  * "morning Q"  : the 30-read dark after the quartz flats and arcs;
  * "morning D1-3": the three 60-read darks, 10 min to ~1 h after the night's last
                   dome flat and science exposure (the long tail);
  * "evening post - pre": the 60-read dark after the quartz minus the one before.

Steps:
  1. For each night, sort the reduced exposures (persist_reduce.py outputs) by time and
     find the darks above.
  2. Per dark, the per-pixel charge (`total`), minus a per-amplifier constant: the median
     over pixels with no persistence flag and a good BPM.
  3. Statistics per apPersist region (HIGH, MED, LOW, none) and per night; the median map
     over nights of each kind of dark, and the median internal-flat level.
  4. Write maps.fits, bmap.md and bmap.json.

Usage:
    persist_bmap.py --night "out5/59620/apR-b-*_inc.npz" [--night ...] \
        --persist cal/apPersist-b-13400061.fits --bpm cal/apBPM-b-39860002.fits --out results/bmap
"""

import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np
from astropy.io import fits

KINDS = ["morning_I", "morning_Q", "morning_D1", "morning_D2", "morning_D3", "evening_diff"]


def tsec(s):
    return datetime.strptime(s[:23], "%Y-%m-%dT%H:%M:%S.%f").timestamp()


def info(f):
    d = np.load(f, mmap_mode=None)
    return dict(f=f, typ=str(d["EXPTYPE"]).strip().upper(), nread=int(d["nread"]),
                t0=tsec(str(d["DATE_OBS"])), dt=float(d["readtime"]))


def charge(f, normal):
    """2. Per-pixel charge of an exposure minus the per-amplifier median of normal pixels."""
    tot = np.load(f)["total"].astype(np.float32)
    for a in range(4):
        sl = slice(512 * a, 512 * (a + 1))
        tot[:, sl] -= np.nanmedian(tot[:, sl][normal[:, sl]])
    return tot


def find(exps):
    """1. The night's calibration darks (file names) by kind."""
    typ = [e["typ"] for e in exps]
    nr = [e["nread"] for e in exps]
    out = {}
    # morning block: the last run of three 60-read darks
    runs = [k for k in range(len(exps) - 2)
            if all(typ[k + t] == "DARK" and nr[k + t] == 60 for t in range(3))]
    if runs:
        k = runs[-1]
        for t in range(3):
            out[f"morning_D{t + 1}"] = exps[k + t]
        rest = exps[k + 3:]
        rt = [e["typ"] for e in rest]
        if "QUARTZFLAT" in rt:
            iq = max(i for i, x in enumerate(rt) if x == "QUARTZFLAT")
            dq = [i for i in range(iq, len(rest)) if rt[i] == "DARK"]
            if dq:
                out["morning_Q"] = rest[dq[0]]
        if "INTERNALFLAT" in rt:
            ii = max(i for i, x in enumerate(rt) if x == "INTERNALFLAT")
            out["morning_Iflat"] = rest[ii]
            di = [i for i in range(ii, len(rest)) if rt[i] == "DARK"]
            if di:
                out["morning_I"] = rest[di[0]]
        # time since the last lit exposure before the morning darks
        lit = [e for e in exps[:k] if e["typ"] in ("DOMEFLAT", "OBJECT", "QUARTZFLAT", "INTERNALFLAT")]
        if lit:
            out["_since_lit_min"] = (exps[k]["t0"] - (lit[-1]["t0"] + lit[-1]["dt"] * lit[-1]["nread"])) / 60
            out["_last_lit"] = lit[-1]["typ"]
    # evening block: the first quartz flat with a dark before and after it
    for i, e in enumerate(exps):
        if e["typ"] != "QUARTZFLAT" or i == 0 or typ[i - 1] != "DARK":
            continue
        after = [j for j in range(i + 1, min(i + 8, len(exps))) if typ[j] == "DARK"]
        if after and nr[after[0]] == nr[i - 1]:
            out["evening_pre"], out["evening_post"] = exps[i - 1], exps[after[0]]
        break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--night", action="append", required=True)
    ap.add_argument("--persist", required=True)
    ap.add_argument("--bpm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = fits.getdata(a.persist, 0).astype(int)
    bpm = fits.getdata(a.bpm, 0).astype(int)
    good = bpm == 0
    edge = np.zeros_like(good)
    edge[4:-4, 4:-4] = True
    normal = (m == 0) & good & edge
    regions = {"HIGH": (m & 1 > 0) & good & edge, "MED": (m & 2 > 0) & (m & 1 == 0) & good & edge,
               "LOW": (m & 4 > 0) & (m & 3 == 0) & good & edge, "none": normal}

    stacks = {k: [] for k in KINDS + ["Iflat"]}
    stats = {}
    for pat in a.night:
        night = os.path.basename(os.path.dirname(pat))
        exps = sorted((info(f) for f in glob.glob(pat)), key=lambda e: e["t0"])
        dk = find(exps)
        st = dict(since_lit_min=dk.get("_since_lit_min"), last_lit=dk.get("_last_lit"))
        maps = {}
        for k in KINDS[:-1]:
            if k in dk:
                maps[k] = charge(dk[k]["f"], normal)
        if "evening_pre" in dk:
            maps["evening_diff"] = charge(dk["evening_post"]["f"], normal) - charge(dk["evening_pre"]["f"], normal)
        if "morning_Iflat" in dk:
            stacks["Iflat"].append(np.load(dk["morning_Iflat"]["f"])["total"].astype(np.float32))
        for k, mp in maps.items():
            stacks[k].append(mp)
            st[k] = {r: [float(np.nanmedian(mp[s])), float(np.nanpercentile(mp[s], 90))]
                     for r, s in regions.items()}
        stats[night] = st
        print(night, {k: round(v["MED"][0], 1) for k, v in st.items() if isinstance(v, dict)}, flush=True)

    # 3./4. median maps over nights
    hdus = [fits.PrimaryHDU()]
    for k, v in stacks.items():
        if v:
            hdus.append(fits.ImageHDU(np.nanmedian(np.array(v), axis=0).astype(np.float32), name=k))
    fits.HDUList(hdus).writeto(os.path.join(a.out, "maps.fits"), overwrite=True)
    json.dump(stats, open(os.path.join(a.out, "bmap.json"), "w"), indent=1)
    lines = ["Per night: median (90th percentile) charge in ADU per region, after removing the "
             "per-amplifier median of unflagged pixels.\n"]
    for k in KINDS:
        lines += [f"\n### {k}\n", "| night | since last lit (min) | HIGH | MED | LOW | none |", "|---|---|---|---|---|---|"]
        for n, st in stats.items():
            if k in st:
                lines.append(f"| {n} | {st['since_lit_min'] or float('nan'):.0f} {st['last_lit'] or ''} | " +
                             " | ".join(f"{st[k][r][0]:.1f} ({st[k][r][1]:.1f})" for r in regions) + " |")
    open(os.path.join(a.out, "bmap.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
