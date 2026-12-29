"""Score persist_pixfit runs on their held-out darks (pixfit.md tables).

Per run: rms over the held-out darks of (data - per-pixel model) medians, split into the
darks right after lit exposures in the morning (the three after the dome flats, by
position in the night) and the rest; and the mean per-pixel rms (rms pixel) against
no correction (rms none).

Usage: persist_noffscore.py RESULTDIR [RESULTDIR ...]
"""
import re
import sys
import numpy as np

for d in sys.argv[1:]:
    rows = []
    for line in open(f"{d}/pixfit.md"):
        m = re.match(r"\| (\d{5}) \| (\S+) \| (\d+) \| (-?\d+) \| (-?\d+) \| (-?\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", line)
        if m:
            rows.append((m.group(1), m.group(2), *[float(x) for x in m.groups()[3:]]))
    if not rows:
        print(d, "no table"); continue
    nights = sorted({r[0] for r in rows})
    dome, other = [], []
    for n in nights:
        rr = [r for r in rows if r[0] == n]
        # the night's darks end with 3 morning darks after the dome flats, then the
        # darks after the quartz and the internal flats
        for i, r in enumerate(rr):
            (dome if len(rr) - 5 <= i < len(rr) - 2 else other).append(r)
    res = lambda rs: np.sqrt(np.mean([(r[2] - r[3]) ** 2 for r in rs]))
    bias = lambda rs: np.mean([r[2] - r[3] for r in rs])
    print(f"{d:40s} dome darks: rms {res(dome):5.2f} bias {bias(dome):+5.2f} | other: rms {res(other):5.2f} "
          f"bias {bias(other):+5.2f} | rms pixel {np.mean([r[6] for r in rows]):5.2f} (none {np.mean([r[5] for r in rows]):5.2f})")
