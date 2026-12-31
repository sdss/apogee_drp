"""Post-processing checks: look through a reduced night for things that need a look.

Each check reads products the pipeline already writes and returns a list of
findings, dicts with

  check    name of the check
  level    'error' (something failed or is missing), 'warn' (out of the normal
           range) or 'info'
  plate, im, fiber   where (None if not relevant)
  value, expected    the measured number and what it should be near
  message  one line for people

run_night() runs them all for one night and returns the list; qadash writes it
into the dashboard night file.  The thresholds are in LIMITS.
"""
import os
import glob
import re

import numpy as np
from astropy.io import fits

from apogee_drp.apred import badfibers

LIMITS = {
    'zero_drop': 0.3,          # mag: exposure zeropoint fainter than the night median by more than this
    'zero_hist_nsig': 4.0,     # robust sigmas from the recent nights' zeropoints
    'sn_drop': 0.6,            # exposure S/N (scaled to the exposure time) below this x the night median
    'visit_sn_ratio': 0.8,     # visit S/N below this x the quadrature sum of the exposure S/N
    'relsnr_low': 0.5,         # fiber S/N below this x the visit's S/N-vs-H fit ...
    'relsnr_frac': 0.10,       # ... in more than this fraction of the stars
    'fiber_exp_drop': 0.5,     # fiber S/N in one exposure below this x its median over the visit
    'fiber_exp_nmax': 10,      # report at most this many fibers per visit
    'tput_dead': 0.05,         # flat-field throughput below this x the median fiber: dead fiber
    'tput_alive': 0.2,         # throughput above this: a fiber on the badfiber list works again
    'nan_frac': 0.2,           # fraction of NaN/zero pixels in an apPlate spectrum
    'visit_frac': 0.8,         # apVisit files / assigned star fibers below this
}


def _has(tab, name):
    """ Column test that ignores case (apPlateSum HDU2 and plateData columns are lower case). """
    return name.upper() in [n.upper() for n in tab.columns.names]


def _known_bad(fiber, mjd, telescope):
    """ True if the fiber is listed as dead (badfiber rows) or weak on this night. """
    return int(fiber) in badfibers.dead_fibers(mjd, telescope) | badfibers.weak_fibers(mjd, telescope)


def _f(level, check, message, plate=None, im=None, fiber=None, value=None, expected=None):
    return {'check': check, 'level': level, 'plate': plate, 'im': im, 'fiber': fiber,
            'value': None if value is None else (round(float(value), 4) if np.isfinite(value) else None),
            'expected': None if expected is None else round(float(expected), 4), 'message': message}


def _objtype(t):
    return np.char.strip(np.array(t['OBJTYPE']).astype(str))


def _robust_sigma(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# ----------------------------------------------------------------------------------------------
# processing: crashes and missing products
# ----------------------------------------------------------------------------------------------

def check_logs(visitdirs):
    """ Tracebacks in the apqa / visit logs of the night. """
    out = []
    for d in visitdirs:
        plate = d.rstrip('/').split('/')[-2]
        for f in sorted(glob.glob(d + '/*_pbs.*.err')):
            try:
                txt = open(f, errors='replace').read()
            except OSError:
                continue
            if 'Traceback' in txt:
                last = [l for l in txt.strip().split('\n') if l.strip()][-1].strip()
                last = re.sub(r'\x1b\[[0-9;]*m', '', last)
                step = os.path.basename(f).split('-')[0]
                out.append(_f('error', 'log_traceback', step + ' failed: ' + last[:200], plate=plate))
    return out


def check_products(load, mjd, visitdirs):
    """ Each science plan should give an apPlateSum, a QA page and apVisit spectra. """
    out = []
    for d in visitdirs:
        plate = d.rstrip('/').split('/')[-2]
        for plan in glob.glob(d + '/' + load.prefix + 'Plan-*.yaml'):
            if 'sky' in os.path.basename(plan):
                continue
            if len(glob.glob(d + '/' + load.prefix + 'PlateSum-*.fits')) == 0:
                out.append(_f('error', 'missing_platesum', 'no apPlateSum for this visit', plate=plate))
            if len(glob.glob(d + '/html/' + load.prefix + 'QA-*.html')) == 0:
                out.append(_f('error', 'missing_qapage', 'no QA page for this visit', plate=plate))
            nvis = len(glob.glob(d + '/' + load.prefix + 'Visit-*.fits'))
            pd = glob.glob(d + '/' + load.prefix + 'PlateData-*.fits')
            nstar = None
            if pd:
                try:
                    t = fits.getdata(pd[0], 1)
                    ot = _objtype(t)
                    sel = np.isin(ot, ['STAR', 'OBJECT', 'HOT_STD', 'SPECTROPHOTO_STD'])
                    if _has(t, 'ASSIGNED'):
                        sel &= np.array(t['ASSIGNED']) == 1
                    if _has(t, 'SPECTROGRAPHID'):
                        sel &= np.array(t['SPECTROGRAPHID']) == 2
                    nstar = int(sel.sum())
                except Exception:
                    pass
            if nvis == 0:
                out.append(_f('warn', 'no_visits', 'no apVisit spectra written (%s assigned APOGEE targets)' %
                              ('?' if nstar is None else nstar), plate=plate, value=0, expected=nstar))
            elif nstar and nvis < LIMITS['visit_frac'] * nstar:
                out.append(_f('warn', 'few_visits', '%d apVisit files for %d assigned APOGEE targets' % (nvis, nstar),
                              plate=plate, value=nvis, expected=nstar))
    return out


def check_exposures_reduced(load, mjd, expfile):
    """ Object exposures of the night without an ap1D. """
    out = []
    if not os.path.exists(expfile):
        return [_f('warn', 'missing_expfits', 'no ' + os.path.basename(expfile))]
    e = fits.getdata(expfile)
    for r in e:
        if str(r['IMAGETYP']).strip().lower() != 'object':
            continue
        num = int(r['NUM'])
        f1 = load.filename('1D', num=num, mjd=mjd, chip='b')
        if not os.path.exists(f1):
            out.append(_f('warn', 'exposure_not_reduced', 'object exposure %d has no ap1D' % num, im=num))
    return out


def check_new_apstars(load, mjd, visitsum, plate):
    """ Stars observed tonight whose apStar was not remade tonight. """
    if visitsum is None:
        return []
    missing = []
    for r in visitsum:
        obj = str(r['APOGEE_ID']).strip()
        if obj in ['', '2M', '2MNone', 'None']:
            continue
        sf = load.filename('Star', obj=obj)
        if not os.path.exists(sf):
            continue  # star not available here (or never combined)
        if not os.path.exists(sf.replace('.fits', '-' + str(mjd) + '.fits')):
            missing.append(obj)
    if len(missing) == 0:
        return []
    return [_f('warn', 'apstar_not_updated', '%d of %d stars observed tonight have no apStar version %s (e.g. %s)' %
               (len(missing), len(visitsum), mjd, ', '.join(missing[:3])), plate=plate,
               value=len(missing), expected=0)]


# ----------------------------------------------------------------------------------------------
# data quality from apPlateSum / apVisitSum / apPlate
# ----------------------------------------------------------------------------------------------

def check_platesum(plate, t1, t2, t3, npix=2048):
    """ Exposure zeropoints, exposure and visit S/N, missing header values. """
    out = []
    zero = np.array(t1['ZERO'], float)
    sn = np.array(t1['SN'], float)[:, 1]
    exptime = np.array(t1['EXPTIME'], float)
    ims = np.array(t1['IM'])
    if len(t1) > 1:
        mz = np.nanmedian(zero)
        for i in range(len(t1)):
            if zero[i] < mz - LIMITS['zero_drop']:
                out.append(_f('warn', 'zero_drop', 'exposure zeropoint %.2f mag below the visit median' % (mz - zero[i]),
                              plate=plate, im=int(ims[i]), value=zero[i], expected=mz))
        snt = sn / np.sqrt(np.maximum(exptime, 1) / np.nanmedian(exptime))
        msn = np.nanmedian(snt)
        for i in range(len(t1)):
            if np.isfinite(snt[i]) and snt[i] < LIMITS['sn_drop'] * msn:
                out.append(_f('warn', 'exposure_sn_drop', 'exposure S/N %.1f vs %.1f for the other exposures' % (sn[i], msn),
                              plate=plate, im=int(ims[i]), value=sn[i], expected=msn))
    for c in ['SECZ', 'SEEING']:
        if _has(t1, c) and np.all(np.array(t1[c], float) == 0):
            out.append(_f('info', 'missing_' + c.lower(), c + ' is 0 for every exposure', plate=plate))
    if np.any(sn <= 0) or np.any(~np.isfinite(sn)):
        out.append(_f('warn', 'exposure_sn_missing', 'S/N not measured for %d exposure(s)' % np.sum(~(sn > 0)), plate=plate))
    # visit row vs the exposures: combining N exposures should give about sqrt(sum S/N^2)
    if t3 is not None and len(t3) > 0 and len(t1) > 1:
        vsn = float(np.array(t3['SN'])[0][1])
        # S/N is per pixel: a dithered visit on a 4096-px grid has sqrt(2) less per pixel
        exp = float(np.sqrt(np.nansum(sn ** 2) * 2048. / npix))
        if exp > 0 and vsn < LIMITS['visit_sn_ratio'] * exp:
            out.append(_f('warn', 'visit_sn_low', 'visit S/N %.1f, %.0f%% of the %.1f expected from its %d exposures' %
                          (vsn, 100 * vsn / exp, exp, len(t1)), plate=plate, value=vsn, expected=exp))
    # fibers that drop in one exposure (fiber or guiding problems during the visit)
    if _has(t2, 'SN') and len(t1) > 1:
        fsn = np.array(t2['SN'], float)[:, :, 1]        # fiber x exposure, green chip
        ot = _objtype(t2)
        star = np.isin(ot, ['STAR', 'OBJECT', 'HOT_STD', 'SPECTROPHOTO_STD'])
        med = np.nanmedian(fsn, axis=1)
        nrep = 0
        for j in np.where(star & (med > 10))[0]:
            k = np.nanargmin(fsn[j])
            if fsn[j, k] < LIMITS['fiber_exp_drop'] * med[j]:
                if nrep < LIMITS['fiber_exp_nmax']:
                    out.append(_f('warn', 'fiber_exposure_drop', 'S/N %.1f in exposure %d vs median %.1f' %
                                  (fsn[j, k], ims[k], med[j]), plate=plate, im=int(ims[k]),
                                  fiber=int(t2['FIBERID'][j]), value=fsn[j, k], expected=med[j]))
                nrep += 1
        if nrep > LIMITS['fiber_exp_nmax']:
            out.append(_f('warn', 'fiber_exposure_drop', '%d fibers in all drop in one exposure' % nrep, plate=plate, value=nrep))
    return out


def check_relsnr(plate, visitsum):
    """ Fibers far below the visit's S/N-vs-H relation. """
    if visitsum is None or len(visitsum) < 20:
        return []
    h = np.array(visitsum['HMAG'], float)
    s = np.array(visitsum['SNR'], float)
    g = np.isfinite(h) & np.isfinite(s) & (s > 0) & (h > 5) & (h < 17)
    if g.sum() < 20:
        return []
    x, y = h[g], np.log10(s[g])
    for _ in range(3):
        p = np.polyfit(x, y, 1)
        r = y - np.polyval(p, x)
        k = r > -np.std(r)
        x, y = x[k], y[k]
    rel = s[g] / 10 ** np.polyval(p, h[g])
    low = rel < LIMITS['relsnr_low']
    out = []
    if low.mean() > LIMITS['relsnr_frac']:
        out.append(_f('warn', 'many_low_snr_fibers', '%d of %d stars below %.0f%% of the S/N-H relation' %
                      (low.sum(), g.sum(), 100 * LIMITS['relsnr_low']), plate=plate, value=low.mean(),
                      expected=LIMITS['relsnr_frac']))
    # slope: S/N should scale like 10^(-0.2 H) for bright stars
    if not (-0.35 < p[0] < -0.1):
        out.append(_f('info', 'snr_slope', 'log S/N vs H slope %.2f (about -0.2 expected)' % p[0], plate=plate,
                      value=p[0], expected=-0.2))
    return out


def _is_dome(header):
    """ True if a flat was taken with the dome lamp.  Quartz light comes in after the robots, so
    it can't show whether a fiber broken there works again. """
    typ = str(header.get('EXPTYPE', '')) + ' ' + str(header.get('IMAGETYP', ''))
    return 'DOME' in typ.upper()


def check_throughput(load, fluxid):
    """Compare the fibers without light in a flat with the ``badfiber`` list.

    Uses the ap1D spectra of the flat, not apFlux: apFlux fills fibers that
    have no light from their neighbors, so a fully dead fiber looks normal
    there.

    Parameters
    ----------
    load : ApLoad
        Loader of the reduction; ``telescope`` and ``ap1D`` are used.
    fluxid : int or str or None
        Exposure number of the flat (``fluxid`` of the plan file).

    Returns
    -------
    findings : list of dict
        ``dead_fiber`` for fibers without light that are not listed and
        ``listed_fiber_has_light`` for listed fibers that work (dome flats
        only).  The list is that of the night the flat was taken.  The FPI
        fibers are skipped.
    """
    if fluxid is None or str(fluxid) in ['0', 'None', '']:
        return []
    try:
        spec = load.ap1D(int(fluxid))
        flux = np.array(spec['b'][1].data, float)
        dome = _is_dome(spec['b'][0].header)
    except Exception:
        return [_f('warn', 'missing_flux', 'cannot read ap1D of flat %s' % fluxid)]
    # Median light of each row relative to the median fiber; no good pixels = no light
    light = np.zeros(len(flux))
    for row in range(len(flux)):
        good = np.isfinite(flux[row]) & (flux[row] != 0)
        if good.any():
            light[row] = np.median(flux[row][good])
    norm = np.median(light)
    if len(light) != 300 or not norm > 0:
        return [_f('warn', 'missing_flux', 'flat %s has no usable light' % fluxid)]
    light /= norm
    mjd = int(fluxid) // 10000 + 55562          # night of the flat, can be before tonight
    listed = badfibers.dead_fibers(mjd, load.telescope)
    skip = badfibers.fpi_fibers(mjd, load.telescope)
    out = []
    for fiber in range(1, 301):
        val = light[300 - fiber]
        if fiber in skip:
            continue
        if val < LIMITS['tput_dead'] and fiber not in listed:
            out.append(_f('warn', 'dead_fiber', 'throughput %.2f in flat %s, not in the badfiber list' %
                          (val, fluxid), fiber=fiber, value=val))
        elif val > LIMITS['tput_alive'] and fiber in listed and dome:
            out.append(_f('warn', 'listed_fiber_has_light', 'in the badfiber list but throughput %.2f in flat %s' %
                          (val, fluxid), fiber=fiber, value=val))
    return out


def check_spectra(load, plate, mjd, t2):
    """ apPlate spectra of target fibers that are mostly NaN or zero. """
    try:
        pl = load.apPlate(int(plate), mjd)
    except Exception:
        return [_f('error', 'missing_applate', 'cannot read apPlate', plate=plate)]
    if pl is None:
        return [_f('error', 'missing_applate', 'cannot read apPlate', plate=plate)]
    ot = _objtype(t2)
    rows = 300 - np.array(t2['FIBERID'])
    targ = np.isin(ot, ['STAR', 'OBJECT', 'HOT_STD', 'SPECTROPHOTO_STD']) & (rows >= 0) & (rows < 300)
    bad = np.zeros(len(t2))
    for c in ['a', 'b', 'c']:
        f = pl[c][1].data[rows[targ], :]
        bad[targ] += np.mean(~np.isfinite(f) | (f == 0), axis=1) / 3
    out = []
    jj = np.where(targ & (bad > LIMITS['nan_frac']))[0]
    for j in jj[:10]:
        out.append(_f('warn', 'bad_spectrum', '%.0f%% of the pixels are NaN or zero' % (100 * bad[j]), plate=plate,
                      fiber=int(t2['FIBERID'][j]), value=bad[j]))
    if len(jj) > 10:
        out.append(_f('warn', 'bad_spectrum', '%d target fibers in all are more than %.0f%% NaN/zero' %
                      (len(jj), 100 * LIMITS['nan_frac']), plate=plate, value=len(jj)))
    return out


def check_history(mjd, zeros, scifile, telescope, nights=30):
    """ Tonight's zeropoints against the last `nights` nights in the monitor Sci table. """
    if scifile is None or not os.path.exists(scifile) or len(zeros) == 0:
        return []
    try:
        s = fits.getdata(scifile, 1)
    except Exception:
        return []
    m = np.array(s['MJD']).astype(int)
    sel = (m < int(mjd)) & (m >= int(mjd) - 3 * nights) & (np.array(s['ZERO'], float) > 0)
    if _has(s, 'TELESCOPE'):
        sel &= np.char.strip(np.array(s['TELESCOPE']).astype(str)) == telescope
    z = np.array(s['ZERO'], float)[sel]
    if len(z) < 20:
        return []
    med, sig = np.median(z), _robust_sigma(z)
    tz = np.nanmedian(zeros)
    if np.isfinite(sig) and sig > 0 and abs(tz - med) > LIMITS['zero_hist_nsig'] * sig:
        return [_f('warn', 'zero_vs_history', "tonight's median zeropoint %.2f vs %.2f +/- %.2f over recent nights" %
                   (tz, med, sig), value=tz, expected=med)]
    return []


def _tidy(out, mjd, telescope):
    """ Lower findings that are expected: configurations with no APOGEE targets (BOSS-only),
    and fibers on the known bad/dead lists. """
    nostar = {o['plate'] for o in out if o['check'] == 'no_visits' and o['expected'] == 0}
    res = []
    for o in out:
        if o['plate'] in nostar:
            if o['check'] in ['exposure_sn_missing', 'missing_secz', 'missing_seeing']:
                continue
            if o['check'] == 'no_visits':
                o = dict(o, level='info', message='no APOGEE targets in this configuration')
        if o['fiber'] is not None and o['level'] == 'warn' and o['check'] != 'listed_fiber_has_light' and _known_bad(o['fiber'], mjd, telescope):
            o = dict(o, level='info', message=o['message'] + ' (known bad fiber)')
        res.append(o)
    return _merge_fibers(res)


def _merge_fibers(out, nmin=3):
    """ A fiber that fails the same check on nmin or more plates of the night is one
    hardware problem, not many: fold those findings into one night-level finding. """
    groups = {}
    for o in out:
        if o['fiber'] is not None and o['plate'] is not None and o['im'] is None:
            groups.setdefault((o['check'], o['level'], o['fiber']), []).append(o)
    merged = {k: v for k, v in groups.items() if len({o['plate'] for o in v}) >= nmin}
    if not merged:
        return out
    res, done = [], set()
    for o in out:
        k = (o['check'], o['level'], o['fiber'])
        if k in merged and o['im'] is None and o['plate'] is not None:
            if k in done:
                continue
            done.add(k)
            v = merged[k]
            plates = sorted({str(x['plate']) for x in v})
            vals = [x['value'] for x in v if x['value'] is not None]
            o = dict(o, plate=None, value=(float(np.median(vals)) if vals else None),
                     message=o['message'] + ' (on %d plates: %s)' % (len(plates), ' '.join(plates)))
        res.append(o)
    return res


# ----------------------------------------------------------------------------------------------

def run_night(load, mjd, scifile=None, verbose=True):
    """ Run all checks for one night.  Returns the list of findings. """
    from apogee_drp.utils import plan as planmod
    mjd = str(mjd)
    redux = os.environ['APOGEE_REDUX'] + '/' + load.apred + '/'
    visitdirs = sorted(glob.glob(redux + 'visit/' + load.telescope + '/*/*/' + mjd + '/'))
    out = []
    out += check_logs(visitdirs)
    out += check_products(load, mjd, visitdirs)
    out += check_exposures_reduced(load, mjd, redux + 'exposures/' + load.instrument + '/' + mjd + '/' + mjd + 'exp.fits')
    zeros = []
    fluxids = set()
    for d in visitdirs:
        ps = glob.glob(d + load.prefix + 'PlateSum-*.fits')
        if not ps:
            continue
        plate = os.path.basename(ps[0]).split('-')[1]
        try:
            h = fits.open(ps[0])
            t1, t2 = h[1].data, h[2].data
            t3 = h[3].data if len(h) > 3 else None
        except Exception as e:
            out.append(_f('error', 'bad_platesum', 'cannot read apPlateSum: ' + str(e), plate=plate))
            continue
        zeros += [z for z in np.array(t1['ZERO'], float) if z > 0]   # plates without stars have ZERO=0
        npix = 2048
        try:
            npix = int(fits.getheader(load.filename('Plate', plate=int(plate), mjd=mjd, chip='b'), 1)['NAXIS1'])
        except Exception:
            pass
        vs = None
        try:
            vh = load.apVisitSum(int(plate), mjd)
            if vh is not None and len(vh) > 1 and vh[1].data is not None and len(vh[1].data) > 0:
                vs = vh[1].data
        except Exception:
            pass
        pf = glob.glob(d + load.prefix + 'Plan-' + plate + '-' + mjd + '.yaml')
        if pf:
            try:
                fluxids.add(str(planmod.load(pf[0], np=True).get('fluxid')))
            except Exception:
                pass
        for fn in (lambda: check_platesum(plate, t1, t2, t3, npix),
                   lambda: check_relsnr(plate, vs),
                   lambda: check_spectra(load, plate, mjd, t2),
                   lambda: check_new_apstars(load, mjd, vs, plate)):
            try:
                out += fn()
            except Exception as e:
                out.append(_f('error', 'check_failed', 'check failed: ' + repr(e)[:200], plate=plate))
    seen = set()                 # the same fiber in two flats is one finding
    for fluxid in sorted(fluxids):
        for o in check_throughput(load, fluxid):
            if o['fiber'] is None or (o['check'], o['fiber']) not in seen:
                out.append(o)
            seen.add((o['check'], o['fiber']))
    out += check_history(mjd, zeros, scifile, load.telescope)
    out = _tidy(out, mjd, load.telescope)
    if verbose:
        for lev in ['error', 'warn', 'info']:
            rows = [o for o in out if o['level'] == lev]
            print('qachecks %s: %d %s' % (mjd, len(rows), lev))
            for o in rows:
                where = ' '.join('%s=%s' % (k, o[k]) for k in ['plate', 'im', 'fiber'] if o[k] is not None)
                print('   %-22s %-28s %s' % (o['check'], where, o['message']))
    return out
