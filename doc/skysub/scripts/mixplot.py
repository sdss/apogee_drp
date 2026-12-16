import pickle, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from apogee_drp.apred.visit import skyeval as se, skymodel as sm
tpl = se.load_templates(se.TEMPLATE_FILE); tw = tpl.pop("wave"); step = np.median(np.diff(tw))
def model(nm, W, v=0.0):
    sig = float(np.nanmedian(np.abs(np.gradient(W)))) * 0.9
    n = int(4 * sig / step) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * step / sig) ** 2); k /= k.sum()
    s = np.convolve(sm.highpass_template(tw, tpl[nm]), k, "same")
    m = np.interp(W, tw * (1 + v / 299792.458), s)
    return m - median_filter(m, 41, mode="nearest")
names = ["moon_apo1", "moon_apo2", "moon_lco", "mid_12712", "mid_10798", "dark_apo", "inj_sun2500", "inj_mg500"]
R = {n: pickle.load(open(f"runs/mix/{n}.pkl", "rb")) for n in names if __import__("os").path.exists(f"runs/mix/{n}.pkl")}
print("%-12s %-7s %8s %8s %8s   (unconstrained LSQ at v=0, error scaled by sqrt(chi2/N))" % ("frame", "tmpl", "f", "err", "2sig_UL"))
for n, r in R.items():
    P = r["plot"]
    for nm in ["sun", "kgiant", "mgiant", "mdwarf"]:
        y = []; m = []; e = []
        for c in range(3):
            ok = np.isfinite(P["Y"][c]); y.append(P["Y"][c][ok]); e.append(P["E"][c][ok]); m.append(model(nm, P["W"][c])[ok])
        y, m, e = map(np.concatenate, (y, m, e))
        w = 1 / e**2; f = np.sum(w * m * y) / np.sum(w * m * m)
        chi = np.sum(w * (y - f * m) ** 2) / len(y)
        err = np.sqrt(1 / np.sum(w * m * m) * max(chi, 1))
        print("%-12s %-7s %8.3f %8.3f %8.3f" % (n, nm, f, err, f + 2 * err))
# figure: moonlit stack vs what 100% moonlight would look like
fig, ax = plt.subplots(4, 1, figsize=(13, 11))
win = [(15330, 15430), (15860, 15960), (16410, 16510), (16700, 16800)]
for a, (lo, hi) in zip(ax, win):
    for n, col, off in [("moon_apo2", "k", 0.0), ("inj_sun2500", "C3", -0.12)]:
        P = R[n]["plot"]
        for c in range(3):
            W = P["W"][c]; s = (W > lo) & (W < hi)
            if not s.any(): continue
            a.plot(W[s], P["Y"][c][s] + off, col, lw=0.8, label=(n if c == 0 or not a.lines else None))
            if n == "moon_apo2": a.plot(W[s], model("sun", W)[s] - 0.06, "C0", lw=0.8)
    a.set_xlim(lo, hi); a.set_ylim(-0.22, 0.08)
ax[0].set_title("Stacked sky continuum features (fraction of continuum). black: moonlit APO 61369/58070028 (moon 99%, 57 deg away)\n"
                "red (offset -0.12): dark frame + injected solar continuum; blue (offset -0.06): Sun if 100% of continuum")
ax[-1].set_xlabel("wavelength (A)")
plt.tight_layout(); plt.savefig("plots2/mix_moon.png", dpi=90)
