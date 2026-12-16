"""Fit the stacked, emission-masked sky-fiber continuum features of a frame
with a non-negative mixture of high-passed stellar templates.

data_hp / level  =  sum_j f_j * T_j,hp(v_j)        (f_j >= 0)

f_j = fraction of the continuum light in template j; 1 - sum f_j is the
featureless part ("constant").  Usage:
  python mixfit.py NAME INSTRUMENT MJD FRAME LSFID CONFSUMMARY|allsky [INJ LEVEL]
"""
import os, sys, time, pickle, warnings
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import nnls
warnings.filterwarnings("ignore")
from apogee_drp.apred.visit import skyeval as se, skymodel as sm

LL = "data+/scratch/general/nfs1/u0914350/skysub/code2/data/skylines/airglow.txt"
name, inst, mjd, frame, lsfid, cs = sys.argv[1:7]
inj = sys.argv[7:9]

if cs != "allsky":
    from pydl.pydlutils.yanny import yanny
    fm = yanny(cs)["FIBERMAP"]
    ft = np.char.strip(np.asarray(fm["fiberType"]).astype(str))
    cat = np.char.strip(np.asarray(fm["category"]).astype(str))
    fid = np.asarray(fm["fiberId"])
    sel = (ft == "APOGEE") & (fid > 0) & (np.char.startswith(cat, "sky") | (np.asarray(fm["assigned"]) == 0))
    se.ROW_SUBSET = np.unique(300 - fid[sel])
d = se.load_frame(inst, mjd, frame, lsfid, confsummary=None if cs == "allsky" else cs)
if inj:
    d = se.inject_continuum(d, inj[0], float(inj[1]))
clean, _ = se.classify_rows(d)
ctx = {"linelist": LL}
print(name, "sky rows", len(clean), flush=True)
t0 = time.time()


def stacks(c, hp_width=41):
    """raw (continuum-included) and high-passed emission-masked stacks."""
    fits_, _ = se._prepare_airglow(d, clean, ctx, c)
    ref = int(clean[0]); wref = d.wave[c, ref]
    emis = se.emission_mask(d, clean, c)
    raws, hps, errs = [], [], []
    for r in clean:
        rem = fits_.fits[int(r)].residual; e = d.err[c, r]
        bad = ~np.isfinite(rem) | ~np.isfinite(e) | (e <= 0) | (e > 1e5)
        rem = np.where(bad, np.nan, rem)
        e = np.where(bad, np.nanmedian(np.where(bad, np.nan, e)), e)
        if r != ref:
            okr = sm.resample(wref, d.wave[c, r], (~bad).astype(float)) > 0.99
            rem = np.where(okr, sm.resample(wref, d.wave[c, r], np.nan_to_num(rem)), np.nan)
            e = np.where(okr, sm.resample(wref, d.wave[c, r], np.nan_to_num(e)), np.nan)
        rem = np.where(emis, np.nan, rem)
        raws.append(rem); hps.append(se._nan_highpass(rem, hp_width))
        errs.append(np.where(np.isfinite(rem), e, np.nan))
    raws, hps, errs = map(np.array, (raws, hps, errs))
    n = np.sum(np.isfinite(hps), axis=0)
    good = n >= max(3, len(clean) // 3)
    raw = np.where(good, sm.robust_mean(raws, axis=0), np.nan)
    hp = np.where(good, sm.robust_mean(hps, axis=0), np.nan)
    err = np.sqrt(np.nanmean(errs**2, axis=0)) / np.sqrt(np.maximum(n, 1))
    ok = np.isfinite(raw)
    x = np.arange(raw.size)
    level = median_filter(np.interp(x, x[ok], raw[ok]), 201, mode="nearest")
    return wref, raw, hp, err, level


S = [stacks(c) for c in range(3)]
print("stacks done %.0fs" % (time.time() - t0), flush=True)

tpl = se.load_templates(se.TEMPLATE_FILE)
twave = tpl.pop("wave")
names = list(tpl)   # sun, kgiant, mgiant, mdwarf
step = np.median(np.diff(twave))
VS = np.arange(-60, 61, 5.0)
VG = np.arange(-250, 251, 5.0)

# per chip: fractional data y, error, and smoothed templates
Y, E, W, SMT = [], [], [], []
for c, (w, raw, hp, err, lev) in enumerate(S):
    y = hp / lev; e = err / np.abs(lev)
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0) & (lev > 5 * np.nanmedian(err))
    Y.append(np.where(ok, y, np.nan)); E.append(e); W.append(w)
    sig = float(np.nanmedian(np.abs(np.gradient(w)))) * 0.9
    n = int(4 * sig / step) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * step / sig) ** 2); k /= k.sum()
    SMT.append({nm: np.convolve(sm.highpass_template(twave, tpl[nm]), k, "same") for nm in names})
OK = [np.isfinite(y) for y in Y]
yv = np.concatenate([Y[c][OK[c]] for c in range(3)])
ev = np.concatenate([E[c][OK[c]] for c in range(3)])
chipv = np.concatenate([np.full(OK[c].sum(), c) for c in range(3)])
N = yv.size

cache = {}
def basis(nm, v):
    key = (nm, v)
    if key not in cache:
        out = []
        for c in range(3):
            m = np.interp(W[c], twave * (1 + v / 299792.458), SMT[c][nm])
            m = m - median_filter(m, 41, mode="nearest")
            out.append(m[OK[c]])
        cache[key] = np.concatenate(out) / ev
    return cache[key]

yw = yv / ev
chi0 = float(np.sum(yw**2))
def fit(cols):
    A = np.column_stack(cols)
    f, rn = nnls(A, yw)
    return f, rn**2

res = {"name": name, "N": N, "chi0": chi0, "nsky": len(clean),
       "level": [float(np.nanmedian(s[4])) for s in S],
       "noise_frac": [float(np.nanmedian(E[c][OK[c]])) for c in range(3)],
       "chi0_chip": [float(np.sum((yw[chipv == c]) ** 2)) for c in range(3)], "Nchip": [int(np.sum(chipv == c)) for c in range(3)]}

# single templates
single = {}
for nm in names:
    vv = VS if nm == "sun" else VG
    best = min(((fit([basis(nm, v)]), v) for v in vv), key=lambda t: t[0][1])
    single[nm] = dict(v=best[1], f=float(best[0][0][0]), chi=best[0][1])
res["single"] = single

def mixture(stars):
    best = None
    for vs in VS:
        bs = basis("sun", vs)
        for vg in VG:
            f, chi = fit([bs] + [basis(nm, vg) for nm in stars])
            if best is None or chi < best[2]:
                best = (vs, vg, chi, f)
    vs, vg, chi, f = best
    return dict(v_sun=vs, v_star=vg, chi=chi, f=dict(zip(["sun"] + stars, map(float, f))),
                k=1 + len(stars) + 2)
res["mix3"] = mixture(["kgiant", "mdwarf"])
res["mix4"] = mixture(["kgiant", "mgiant", "mdwarf"])
# velocity distribution: sun at best v + each star template at many velocities
VD = np.arange(-200, 201, 20.0)
cols = [basis("sun", res["mix4"]["v_sun"])] + [basis(nm, v) for nm in ["kgiant", "mgiant", "mdwarf"] for v in VD]
f, chi = fit(cols)
res["vdist"] = dict(chi=chi, f_sun=float(f[0]), f=f[1:].reshape(3, -1), vgrid=VD, k=len(cols) + 1)

# per chip chi2 and model for the best mixture
m4 = res["mix4"]
cols = [basis("sun", m4["v_sun"])] + [basis(nm, m4["v_star"]) for nm in ["kgiant", "mgiant", "mdwarf"]]
model = np.column_stack(cols) @ np.array(list(m4["f"].values()))
res["mix4"]["chi_chip"] = [float(np.sum((yw - model)[chipv == c] ** 2)) for c in range(3)]
models = []
i0 = 0
for c in range(3):
    mm = np.full(Y[c].shape, np.nan); n = OK[c].sum()
    mm[OK[c]] = model[i0:i0 + n] * ev[i0:i0 + n]; i0 += n
    models.append(mm)
res["plot"] = dict(W=W, Y=Y, E=E, M=models, raw=[s[1] for s in S], level=[s[4] for s in S])
res["time"] = time.time() - t0

def summ(label, chi, k):
    exc = chi0 - N
    print("  %-8s chi2/N %.3f  dchi2 %9.1f  frac of excess explained %5.1f%%  (k=%d)"
          % (label, chi / N, chi0 - chi, 100 * (chi0 - chi) / exc if exc > 0 else np.nan, k))
print("%s  N=%d  level/chip %s  noise(frac)/chip %s" % (name, N, " ".join("%.0f" % l for l in res["level"]),
      " ".join("%.4f" % x for x in res["noise_frac"])))
summ("none", chi0, 0)
for nm, s in single.items():
    summ(nm, s["chi"], 2); print("           v=%.0f f=%.3f" % (s["v"], s["f"]))
for k in ("mix3", "mix4"):
    summ(k, res[k]["chi"], res[k]["k"])
    print("           v_sun=%.0f v_star=%.0f f=%s const=%.3f" % (res[k]["v_sun"], res[k]["v_star"],
          {a: round(b, 3) for a, b in res[k]["f"].items()}, 1 - sum(res[k]["f"].values())))
summ("vdist", res["vdist"]["chi"], res["vdist"]["k"])
print("           f_sun=%.3f  sum f(kg,mg,md)=%s" % (res["vdist"]["f_sun"], np.round(res["vdist"]["f"].sum(1), 3)))
print("  per chip chi2/N none:", " ".join("%.3f" % (a / b) for a, b in zip(res["chi0_chip"], res["Nchip"])),
      " mix4:", " ".join("%.3f" % (a / b) for a, b in zip(res["mix4"]["chi_chip"], res["Nchip"])))
os.makedirs("runs/mix", exist_ok=True)
pickle.dump(res, open(f"runs/mix/{name}.pkl", "wb"))
