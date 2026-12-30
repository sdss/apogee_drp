"""Data export for the interactive QA dashboard.

The dashboard is one static page (``data/qadash/index.html``, copied to
``$APOGEE_REDUX/<apred>/qa/dash/``) that reads small JSON files, so it works
from SAS (static files behind the SDSS login) with no server.  This module
writes those files from the products the pipeline already makes:

  visit/<tel>/<field>/<plate>/<mjd>/html/<prefix>QAdata-<plate>-<mjd>.json
      exposure table (apPlateSum HDU1), visit row (HDU3), fiber table
      (apPlateSum HDU2 + apVisitSum) and the per-fiber throughput.
  visit/.../html/<prefix>QAspec-<plate>-<mjd>.bin
      apPlate spectra for every fiber: float16, 3 chips x 1024 pixels (binned from 2048 or 4096),
      on a common wavelength grid stored in the JSON.
  qa/dash/<tel>/<mjd>.json
      the night: its visits, all exposures (from <mjd>exp.fits) and the
      results of the post-processing checks (apred/qachecks.py).
  qa/dash/<tel>/nights.json
      one summary row per night, updated in place.

Nothing here changes the existing QA pages.
"""
import os
import glob
import json
import re
import shutil

import numpy as np
from astropy.io import fits


CHIPS = ['a', 'b', 'c']


def _has(tab, name):
    """ Column test that ignores case (apPlateSum HDU2 and plateData columns are lower case). """
    return name.upper() in [n.upper() for n in tab.columns.names]


def _isfps(mjd, telescope):
    if telescope == 'lco25m':
        return int(mjd) > 59808
    return int(mjd) > 59556


def _clean(x):
    """ Make a value JSON-safe (numpy scalars/arrays, bytes, NaN -> None). """
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if not np.isfinite(x) else round(x, 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, bytes):
        return x.decode().strip()
    if isinstance(x, str):
        return x.strip()
    return x


def _columns(tab, names):
    """ Columns of a FITS table as a dict of lists (missing ones are skipped). """
    out = {}
    have = {n.upper(): n for n in tab.columns.names}
    for n in names:
        if n.upper() in have:
            out[n.lower()] = _clean(np.array(tab[have[n.upper()]]))
    return out


def _write_json(fn, obj):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    tmp = fn + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(_clean(obj), f, separators=(',', ':'))
    os.replace(tmp, fn)


def visit_files(load, plate, mjd):
    fps = _isfps(mjd, load.telescope)
    platesum = load.filename('PlateSum', plate=int(plate), mjd=str(mjd), fps=fps)
    htmldir = os.path.dirname(platesum) + '/html/'
    base = '%s-%s' % (plate, mjd)
    return platesum, htmldir + load.prefix + 'QAdata-' + base + '.json', htmldir + load.prefix + 'QAspec-' + base + '.bin'


def export_visit(load, plate, mjd, fluxid=None, spectra=True):
    """ Write the dashboard JSON (and spectra) for one plate/configuration visit.
    Returns the summary row used in the night file, or None. """
    plate, mjd = str(plate), str(mjd)
    platesum, jsonfile, specfile = visit_files(load, plate, mjd)
    if os.path.exists(platesum) is False:
        print('qadash: no ' + os.path.basename(platesum))
        return None
    hdul = fits.open(platesum)
    t1 = hdul[1].data
    t2 = hdul[2].data
    t3 = hdul[3].data if len(hdul) > 3 else None
    field = platesum.split('/')[-4]
    nexp = len(t1)

    expcols = ['IM', 'DATEOBS', 'EXPTIME', 'NREADS', 'SECZ', 'SEEING', 'FWHM', 'GDRMS', 'DITHER',
               'ZERO', 'ZERORMS', 'ZERONORM', 'SKY', 'SN', 'SNC', 'ALTSN', 'NSN', 'SNRATIO',
               'MOONDIST', 'MOONPHASE']
    out = {'plate': plate, 'mjd': int(mjd), 'field': field, 'telescope': load.telescope,
           'apred': load.apred, 'prefix': load.prefix, 'nexp': nexp,
           'chips': ['a (red)', 'b (green)', 'c (blue)'],
           'exposures': _columns(t1, expcols)}
    if t3 is not None and len(t3) > 0:
        out['visit'] = _columns(t3, ['SN', 'ALTSN', 'SNC', 'ZERO', 'SKY'])

    # fibers: apPlateSum HDU2, sorted by fiber
    ordr = np.argsort(t2['FIBERID'])
    t2 = t2[ordr]
    fib = _columns(t2, ['FIBERID', 'OBJTYPE', 'OBJECT', 'TMASS_STYLE', 'HMAG', 'JMAG', 'KMAG', 'RA', 'DEC',
                        'ZETA', 'ETA', 'ASSIGNED', 'ON_TARGET', 'VALID'])
    if _has(t2, 'SN'):
        fib['sn'] = _clean(np.array(t2['SN']))          # [fiber][exposure][chip]
    if _has(t2, 'OBSMAG'):
        fib['obsmag'] = _clean(np.array(t2['OBSMAG']))
    nf = len(t2)
    fiberid = np.array(t2['FIBERID'])

    # apVisitSum: combined visit S/N, flags and carton per fiber
    vsnr = np.full(nf, np.nan)
    vflags = [''] * nf
    carton = [''] * nf
    try:
        vs = load.apVisitSum(int(plate), mjd)
        vdat = vs[1].data if vs is not None and len(vs) > 1 else None
    except Exception:
        vdat = None
    nvisits = 0
    if vdat is not None and len(vdat) > 0:
        nvisits = len(vdat)
        idx = {int(f): i for i, f in enumerate(fiberid)}
        for r in vdat:
            i = idx.get(int(r['FIBERID']))
            if i is None:
                continue
            vsnr[i] = r['SNR']
            if _has(vdat, 'VISITFLAGS'):
                vflags[i] = str(r['VISITFLAGS']).strip()
            if _has(vdat, 'FIRSTCARTON'):
                carton[i] = str(r['FIRSTCARTON']).strip()
    fib['visit_snr'] = _clean(vsnr)
    fib['visitflags'] = vflags
    fib['carton'] = carton

    # relative S/N: observed / linear fit of log S/N vs H for the stars (as the QA plots do)
    rel = np.full(nf, np.nan)
    hm = np.array(t2['HMAG'], float)
    good = np.isfinite(vsnr) & (vsnr > 0) & (hm > 5) & (hm < 17)
    if good.sum() > 10:
        x, y = hm[good], np.log10(vsnr[good])
        for _ in range(3):
            p = np.polyfit(x, y, 1)
            r = y - np.polyval(p, x)
            k = r > -np.std(r)
            x, y = x[k], y[k]
        rel[good] = vsnr[good] / 10 ** np.polyval(p, hm[good])
        out['snfit'] = {'slope': float(p[0]), 'intercept': float(p[1])}
    fib['relsnr'] = _clean(rel)

    # throughput from the dome flat (median over pixels, normalized), per chip
    if fluxid is not None and str(fluxid) not in ['0', 'None', '']:
        try:
            flux = load.apFlux(int(fluxid))
            tput = np.full((nf, 3), np.nan)
            rows = 300 - fiberid
            for ic, c in enumerate(CHIPS):
                med = np.nanmedian(flux[c][1].data, axis=1)
                ok = (rows >= 0) & (rows < len(med))
                tput[ok, ic] = med[rows[ok]] / np.nanmax(med[rows[ok]])
            fib['throughput'] = _clean(tput)
            out['fluxid'] = int(fluxid)
        except Exception as e:
            print('qadash: no throughput (' + str(e) + ')')
    out['fibers'] = fib
    out['nfibers'] = nf
    out['nvisits'] = nvisits

    # spectra: apPlate flux for every fiber, binned to 1024 px per chip, float16
    if spectra and nvisits:
        try:
            pl = load.apPlate(int(plate), mjd)
            waves = []
            spec = np.full((nf, 3, 1024), np.nan, np.float32)
            rows = 300 - fiberid
            for ic, c in enumerate(CHIPS):
                f = pl[c][1].data
                w = pl[c][4].data
                wmed = np.nanmedian(w, axis=0)
                nb = f.shape[1] // 1024
                waves.append(wmed[:1024 * nb].reshape(-1, nb).mean(axis=1))
                ok = (rows >= 0) & (rows < f.shape[0])
                with np.errstate(all='ignore'):
                    spec[ok, ic, :] = np.nanmean(f[rows[ok], :1024 * nb].reshape(ok.sum(), 1024, nb), axis=2)
            spec[~np.isfinite(spec)] = np.nan
            os.makedirs(os.path.dirname(specfile), exist_ok=True)
            spec.astype(np.float16).tofile(specfile + '.tmp')
            os.replace(specfile + '.tmp', specfile)
            out['spec'] = {'file': os.path.basename(specfile), 'dtype': 'float16', 'shape': [nf, 3, 1024],
                           'wave': [_clean(np.round(w, 2)) for w in waves]}
        except Exception as e:
            print('qadash: no spectra (' + str(e) + ')')

    _write_json(jsonfile, out)
    print('qadash: wrote ' + jsonfile)

    sn = np.array(t3['SN'][0]) if (t3 is not None and len(t3) > 0) else np.nanmedian(np.array(t1['SN']), axis=0)
    return {'plate': plate, 'field': field, 'nexp': nexp, 'exptime': float(np.sum(t1['EXPTIME'])),
            'dateobs': str(t1['DATEOBS'][0]), 'zero': float(np.nanmedian(t1['ZERO'])),
            'seeing': float(np.nanmedian(t1['SEEING'])), 'sn': _clean(sn), 'nvisits': nvisits,
            'nstars': int(np.sum(np.isin(np.char.strip(np.array(t2['OBJTYPE']).astype(str)),
                                         ['STAR', 'OBJECT', 'HOT_STD', 'SPECTROPHOTO_STD']))),
            'medrelsnr': _clean(np.nanmedian(rel)) if np.isfinite(rel).any() else None,
            'data': os.path.relpath(jsonfile, os.environ['APOGEE_REDUX'] + '/' + load.apred)}


def export_night(load, mjd, visits=None, checks=None):
    """ Write qa/dash/<tel>/<mjd>.json and update nights.json.
    visits: list of export_visit() rows (made here from the apPlateSum files if None). """
    mjd = str(mjd)
    redux = os.environ['APOGEE_REDUX'] + '/' + load.apred + '/'
    if visits is None:
        visits = []
        for ps in sorted(glob.glob(redux + 'visit/' + load.telescope + '/*/*/' + mjd + '/' + load.prefix + 'PlateSum-*.fits')):
            plate = os.path.basename(ps).split('-')[1]
            r = export_visit(load, plate, mjd, spectra=False)
            if r is not None:
                visits.append(r)
    visits = [v for v in visits if v is not None]
    visits.sort(key=lambda v: v['dateobs'])
    night = {'mjd': int(mjd), 'telescope': load.telescope, 'apred': load.apred, 'visits': visits}

    expfile = redux + 'exposures/' + load.instrument + '/' + mjd + '/' + mjd + 'exp.fits'
    if os.path.exists(expfile):
        e = fits.getdata(expfile)
        night['exposures'] = _columns(e, ['NUM', 'DATEOBS', 'IMAGETYP', 'PLATEID', 'NFRAMES', 'SEEING', 'ALT',
                                          'QRTZ', 'THAR', 'UNE', 'FFS', 'LN2LEVEL', 'DITHPIX'])
    if checks is not None:
        night['checks'] = checks
    dashdir = redux + 'qa/dash/' + load.telescope + '/'
    _write_json(dashdir + mjd + '.json', night)

    # nights.json: one row per night
    nfile = dashdir + 'nights.json'
    rows = json.load(open(nfile)) if os.path.exists(nfile) else []
    rows = [r for r in rows if str(r['mjd']) != mjd]
    # configurations with no APOGEE spectra (BOSS-only) have S/N and zeropoint 0: leave them out
    sci = [v for v in visits if v.get('nvisits')]
    sn = [v['sn'][1] for v in sci if v.get('sn') and v['sn'][1] is not None]
    zero = [v['zero'] for v in sci if v.get('zero') is not None and v['zero'] > 0]
    nflag = {}
    for c in (checks or []):
        nflag[c['level']] = nflag.get(c['level'], 0) + 1
    rows.append({'mjd': int(mjd), 'nvisits': len(visits),
                 'nexp': int(sum(v['nexp'] for v in visits)),
                 'medsn': float(np.median(sn)) if sn else None,
                 'medzero': float(np.median(zero)) if zero else None,
                 'flags': nflag})
    rows.sort(key=lambda r: r['mjd'])
    _write_json(nfile, rows)
    return night


def run_night(load, mjd, checks=True, spectra=True, scifile=None):
    """ Export every visit of the night, run the checks, write the night files and
    install the page.  This is what bin/apqadash runs after the QA step. """
    from apogee_drp.utils import plan as planmod
    mjd = str(mjd)
    redux = os.environ['APOGEE_REDUX'] + '/' + load.apred + '/'
    rows = []
    for ps in sorted(glob.glob(redux + 'visit/' + load.telescope + '/*/*/' + mjd + '/' + load.prefix + 'PlateSum-*.fits')):
        plate = os.path.basename(ps).split('-')[1]
        fluxid = None
        pf = os.path.dirname(ps) + '/' + load.prefix + 'Plan-' + plate + '-' + mjd + '.yaml'
        if os.path.exists(pf):
            try:
                fluxid = planmod.load(pf, np=True).get('fluxid')
            except Exception:
                pass
        try:
            rows.append(export_visit(load, plate, mjd, fluxid=fluxid, spectra=spectra))
        except Exception as e:
            print('qadash: export of plate ' + plate + ' failed: ' + repr(e))
    found = None
    if checks:
        from apogee_drp.apred import qachecks
        if scifile is None:
            scifile = redux + 'monitor/' + load.instrument + 'Sci.fits'
        found = qachecks.run_night(load, mjd, scifile=scifile)
    night = export_night(load, mjd, visits=rows, checks=found)
    install_app(load.apred)
    return night


def install_app(apred):
    """ Copy the dashboard page into $APOGEE_REDUX/<apred>/qa/dash/. """
    src = os.path.join(os.environ['APOGEE_DRP_DIR'], 'data', 'qadash', 'index.html')
    dst = os.environ['APOGEE_REDUX'] + '/' + apred + '/qa/dash/index.html'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)
    return dst


def bundle(apred, telescope, mjds, outfile, plotlyjs=None, spectra=True):
    """ One self-contained HTML file with the page and the data of the given nights
    inlined (for viewing without a web server, or sending to someone).  plotlyjs: path of a
    local plotly.min.js to inline, for viewing with no network.  spectra=False leaves out
    the spectra (~2.4 MB per visit). """
    import base64
    redux = os.environ['APOGEE_REDUX'] + '/' + apred + '/'
    files = {}
    def add(rel, binary=False):
        fn = redux + rel
        if binary:
            files[rel] = base64.b64encode(open(fn, 'rb').read()).decode()
        else:
            files[rel] = json.load(open(fn))
    add('qa/dash/' + telescope + '/nights.json')
    for m in mjds:
        rel = 'qa/dash/' + telescope + '/' + str(m) + '.json'
        add(rel)
        for v in files[rel]['visits']:
            add(v['data'])
            sp = files[v['data']].get('spec')
            if sp and spectra:
                add(os.path.dirname(v['data']) + '/' + sp['file'], binary=True)
    page = open(os.path.join(os.environ['APOGEE_DRP_DIR'], 'data', 'qadash', 'index.html')).read()
    if plotlyjs is not None:
        page = re.sub(r'<script src="[^"]*plotly[^"]*"></script>',
                      lambda m: '<script>' + open(plotlyjs).read() + '</script>', page, count=1)
    page = page.replace('<!--BUNDLE-->', '<script>window.QADASH_BUNDLE = ' + json.dumps(files, separators=(',', ':')) + ';</script>', 1)
    with open(outfile, 'w') as f:
        f.write(page)
    return outfile
