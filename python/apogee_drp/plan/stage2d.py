"""
The 2D stage's driver steps: ``2d``, ``calib1d`` and ``visit``.

A night now runs as

    3d -> psf -> 2d -> cal -> calib1d -> visit

(design: docs/design/ap2d-stage.md, sections 4.2-4.11).  ``psf`` and
``cal`` are today's ``rundailycals``, split by calibration type
(``apogeedrp.run``).  This module holds the three new steps:

* ``2d`` (:func:`run2d`): resolve the night's recipes, then extract every
  exposure that needs it into its ap1X, one Slurm task per exposure
  (``ap2d --num N --substeps 2d`` with the recipe on the command line).
* ``calib1d`` (:func:`runcalib1d`): after ``cal`` has finished, resolve the
  recipes again, so the calibration part uses the products that were
  actually built, and write each exposure's ap1D (``--substeps calib1d``),
  a few tasks of many exposures each (exposures with the same calibration
  part share a task).
* ``visit`` (:func:`runvisit`): write the plan files (``makeplanfiles``,
  until M8 writes them from the recipes) and run ``ap1dvisit`` on the
  visit and sky plans only (``apred --flag 100``: no ap3d, no ap2d).

Each driver resolves the recipes once per night, before it submits any
task (:func:`night_recipes`).  The tasks only get their exposure's recipe.
The recipes are kept as a record in the night's ``logs/apRecipe-MJD.yaml``
(the ``2d`` part, then the ``calib1d`` part), and in the ``exposure_recipe``
table once it exists (docs/design/sql/apogee_drp_exposure_recipe.sql,
applied by hand).

The exposure status goes to ``exposure_status`` as for ap3d, with proctype
``AP2D`` (ap1X written with the recipe's extraction key) and ``CALIB1D``
(ap1D written with the recipe's calibration key).
"""

import os
from datetime import datetime

import numpy as np
import yaml
from astropy.io import fits
from astropy.table import Table
from dlnpyutils import utils as dln

from . import recipe as reciperules

# Exposure-status rows: the ap3d layout (apogeedrp.AP3D_STATUS_DTYPE),
# without QA values
CHIPS = ('a', 'b', 'c')


# --------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------
def night_okay(load, expinfo, db=None, logger=None):
    """
    QA result of each exposure of a night, without reading images if possible.

    1. The QA mask from exposure_status (written by ap3d's gather), else the
       chip-b ap2D header (QAMASK).
    2. For exposures with neither (older ap2Ds), today's check.check, which
       reads the ap2D.

    Returns an array of bool, in expinfo's order.
    """
    from . import check, masterqa
    if logger is None:
        logger = dln.basiclogger()
    nums = [int(n) for n in expinfo['num']]
    qa = masterqa.exposure_qa(load, nums, db=db)
    unknown = [n for n in nums if qa.get(n) is None]
    okay = {n: (qa[n] == 0) for n in nums if qa.get(n) is not None}
    if unknown:
        logger.info('%d exposures without a stored QA result: running check.check' % len(unknown))
        chk = check.check(unknown, load.apred, load.telescope, verbose=False)
        for n, ok in zip(chk['num'], chk['okay']):
            okay[int(n)] = bool(ok)
    return np.array([bool(okay.get(n, False)) for n in nums])


def night_recipes(load, mjd, db=None, logger=None, expinfo=None):
    """
    Resolve the recipe of every exposure of one night (recipe.resolve_night).

    1. The night's exposures from the database (getexpinfo).
    2. Their QA results (night_okay).
    3. The master calibration entries for the night (data/cal/<instrument>.par).
    4. The rules, with the products that exist now (recipe.DiskProducts).

    Returns (recipes, visits, expinfo).
    """
    import apogee_drp
    from . import apogeedrp
    from ..apred.cal.index import getcal
    if logger is None:
        logger = dln.basiclogger()
    mjd = int(mjd)
    if expinfo is None:
        expinfo = apogeedrp.getexpinfo(load, [mjd], logger=logger, verbose=False)
    if expinfo is None or len(expinfo) == 0:
        return [], [], expinfo
    okay = night_okay(load, expinfo, db=db, logger=logger)
    calfile = os.environ['APOGEE_DRP_DIR'] + '/data/cal/' + load.instrument + '.par'
    caldata = getcal(calfile, mjd)
    recipes, visits = reciperules.resolve_night(
        expinfo, okay, mjd, load.telescope, load.apred,
        reciperules.DiskProducts(load), caldata,
        dailylsf_on=apogee_drp.dailylsf_enabled())
    return recipes, visits, expinfo


def recipe_file(load, mjd):
    """ The night's recipe record: exposures/<inst>/<mjd>/logs/apRecipe-<mjd>.yaml."""
    expdir = os.path.dirname(load.filename('2D', num=0, mjd=str(mjd), chip='a'))
    return os.path.join(expdir, 'logs', load.prefix + 'Recipe-%s.yaml' % str(mjd))


def _plain(value):
    """ YAML-safe copy of a recipe value (numpy scalars to Python)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_recipes(load, mjd, recipes, part, logger=None):
    """
    Keep the night's recipes as a record (the part a driver resolved).

    The file holds one entry per part ('2d', 'calib1d'), each with the
    resolution time and the recipes; a rerun replaces that part.
    """
    filename = recipe_file(load, mjd)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    record = {}
    if os.path.exists(filename):
        with open(filename) as f:
            record = yaml.safe_load(f) or {}
    record[part] = {'resolved_time': str(datetime.now()),
                    'recipes': [_plain(r.todict()) for r in recipes]}
    tmp = filename + '.tmp'
    with open(tmp, 'w') as f:
        yaml.safe_dump(record, f, sort_keys=False)
    os.replace(tmp, filename)
    if logger is not None:
        logger.info('Recipes (%s) written to %s' % (part, filename))
    return filename


# The exposure_recipe columns each driver writes (docs/design/sql/
#  apogee_drp_exposure_recipe.sql); the calib1d tasks' results come later
RECIPE_COMMON = ['num', 'mjd', 'apred_vers', 'v_apred', 'instrument', 'telescope',
                 'exptype', 'rule', 'reason', 'resolved_time']
RECIPE_PART = {'2d': ['psfid', 'modelpsf', 'exttype', 'extraction_key'],
               'calib1d': ['psfid', 'modelpsf', 'exttype', 'extraction_key',
                           'fluxid', 'waveid', 'fpiid', 'lsfid', 'shift_method',
                           'calibration_key']}
# What the calib1d tasks did, read back from the ap1D headers
RECIPE_RESULT = ['shift_used', 'shift_ok', 'fpiflux', 'fpisky', 'calibrated_time']


def calib1d_result(load, rec):
    """
    What the calib1d task did for one exposure, from its ap1D (chip a header):
    shift_used (WSHIFT), shift_ok (WSHIFTOK), fpiflux (FPIFLUX), fpisky
    (FPISKY, km/s) and calibrated_time (the file's time).  None if there is
    no ap1D.
    """
    from astropy.io import fits
    files = ap1d_files(load, rec.num)
    if len(files) == 0 or not os.path.exists(files[0]):
        return None
    try:
        h = fits.getheader(files[0], 0)
    except Exception:
        return None
    def num(key):
        v = h.get(key)
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None
    return {'shift_used': str(h.get('WSHIFT', '')), 'shift_ok': bool(h.get('WSHIFTOK', True)),
            'fpiflux': num('FPIFLUX'), 'fpisky': num('FPISKY'),
            'calibrated_time': str(datetime.fromtimestamp(os.path.getmtime(files[0])))}


def _int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def recipe_rows(load, recipes, part, results=None):
    """ exposure_recipe rows for the recipes (the columns of the part).

    results : dict, optional
       num -> calib1d_result; adds the RECIPE_RESULT columns (calib1d part).
    """
    from ..apred import ap2d, calib1d
    from ..utils import plan as planutils
    try:
        vers = planutils.getgitvers()
    except Exception:
        vers = ''
    now = str(datetime.now())
    rows = []
    for r in recipes:
        row = {'num': int(r.num), 'mjd': int(r.mjd), 'apred_vers': load.apred, 'v_apred': vers,
               'instrument': load.instrument, 'telescope': load.telescope,
               'exptype': str(r.exptype), 'rule': str(_plain(r.rule)), 'reason': str(r.reason),
               'resolved_time': now,
               'psfid': _int(r.psfid), 'modelpsf': '' if r.modelpsf in (None, 0) else str(r.modelpsf),
               'exttype': int(r.exttype or 0),
               'extraction_key': (ap2d.extraction_key(r.psfid, r.modelpsf, r.exttype)
                                  if _int(r.psfid) > 0 else ''),
               'fluxid': _int(r.fluxid), 'waveid': _int(r.waveid), 'fpiid': _int(r.fpiid),
               'lsfid': _int(r.lsfid), 'shift_method': str(r.shift_method),
               'calibration_key': calib1d.calibration_key(
                   fluxid=r.fluxid or 0, waveid=r.waveid or 0, fpiid=r.fpiid or 0,
                   shift=task_shift(r))}
        cols = RECIPE_COMMON + RECIPE_PART[part]
        if results is not None:
            res = results.get(int(r.num)) or {}
            for k in RECIPE_RESULT:
                row[k] = res.get(k)
            cols = cols + RECIPE_RESULT
        rows.append({k: row[k] for k in cols})
    if not rows:
        return Table()
    if results is None:
        return Table(rows=rows)
    # Columns with missing values: masked, so the DB gets NULL
    out = Table()
    for k in rows[0].keys():
        vals = [row[k] for row in rows]
        if any(v is None for v in vals):
            fill = {'shift_used': '', 'shift_ok': False, 'calibrated_time': ''}.get(k, np.nan)
            col = np.ma.masked_array([fill if v is None else v for v in vals],
                                     mask=[v is None for v in vals])
            out[k] = col
        else:
            out[k] = vals
    return out


def ingest_recipes(load, recipes, part, db=None, logger=None, results=None):
    """
    Load the recipes into exposure_recipe (updated in place), if the table exists.

    The table is new (docs/design/sql/apogee_drp_exposure_recipe.sql) and
    applied by hand; until it is, the night's apRecipe yaml file is the record.
    """
    from . import masterqa
    from ..database import apogeedb
    if logger is None:
        logger = dln.basiclogger()
    if len(recipes) == 0:
        return False
    closedb = db is None
    try:
        if db is None:
            db = apogeedb.DBSession()
        if not masterqa._columns(db, 'exposure_recipe'):
            logger.info('exposure_recipe does not exist yet: recipes kept in the apRecipe file only')
            return False
        db.ingest('exposure_recipe', recipe_rows(load, recipes, part, results=results),
                  onconflict='update')
        return True
    except Exception as e:
        logger.info('exposure_recipe not loaded: ' + str(e))
        return False
    finally:
        if closedb and db is not None:
            db.close()


# --------------------------------------------------------------------------
# Task commands
# --------------------------------------------------------------------------
def _opt(name, value):
    return '' if value in (None, 0, '0', '') else ' --%s %s' % (name, value)


def extract_command(rec, load, clobber=False):
    """ The 2d task of one exposure: bin/ap2d with the night's recipe record."""
    cmd = 'ap2d --num %d --apred %s --telescope %s --recipefile %s' % (
        int(rec.num), load.apred, load.telescope, recipe_file(load, rec.mjd))
    cmd += ' --substeps 2d --unlock'
    if clobber:
        cmd += ' --clobber'
    return cmd


def calib1d_command(nums, rec, load):
    """ The calib1d task of exposures of one night, from the recipe record."""
    cmd = 'ap2d --num %s --apred %s --telescope %s --recipefile %s' % (
        ' '.join(str(int(n)) for n in nums), load.apred, load.telescope,
        recipe_file(load, rec.mjd))
    cmd += ' --substeps calib1d'
    return cmd


def task_shift(rec):
    """ The shift a calib1d task uses: a planned FPI shift is 'auto' (FPI if lit, else sky)."""
    shift = rec.shift_method if rec.shift_method in ('fpi', 'sky', 'none') else 'none'
    return 'auto' if shift == 'fpi' else shift


def calibration_part(rec):
    """ The exposures that share a calib1d task: the same night and calibration part."""
    return (int(rec.mjd), rec.psfid, rec.modelpsf, rec.fluxid, rec.waveid, rec.fpiid, rec.shift_method)


# --------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------
def ap1x_files(load, num):
    """ The exposure's a, b, c ap1X files (as ap2d.extract writes them)."""
    outdir = os.path.dirname(load.filename('1D', num=int(num)))
    suffix = '.fits.fz' if '1X' in getattr(load, 'fz_write', ()) else '.fits'
    return [os.path.join(outdir, load.prefix + '1X-' + ch + '-%08d' % int(num) + suffix) for ch in CHIPS]


def ap1d_files(load, num):
    """ The exposure's a, b, c ap1D files (either suffix)."""
    outdir = os.path.dirname(load.filename('1D', num=int(num)))
    out = []
    for ch in CHIPS:
        base = os.path.join(outdir, load.prefix + '1D-' + ch + '-%08d' % int(num))
        out.append(base + '.fits.fz' if os.path.exists(base + '.fits.fz') else base + '.fits')
    return out


def _keys(files, card):
    """ The header card of each file (None if missing or unreadable)."""
    keys = []
    for f in files:
        try:
            keys.append(fits.getheader(f, 0).get(card))
        except Exception:
            keys.append(None)
    return keys


def extraction_current(load, rec):
    """ The exposure's ap1X exist with the recipe's extraction key."""
    from ..apred import ap2d
    if rec.psfid in (None, 0):
        return False
    key = ap2d.extraction_key(rec.psfid, rec.modelpsf, rec.exttype)
    files = ap1x_files(load, rec.num)
    return all(os.path.exists(f) for f in files) and all(k == key for k in _keys(files, 'R2DXKEY'))


def status_rows(load, recipes, proctype, pbskey, success):
    """ exposure_status rows (the AP3D layout, no QA values) for some recipes."""
    from . import apogeedrp
    rows = np.zeros(len(recipes), dtype=apogeedrp.AP3D_STATUS_DTYPE)
    rows['apred_vers'] = load.apred
    rows['telescope'] = load.telescope
    rows['instrument'] = load.instrument
    rows['proctype'] = proctype
    rows['pbskey'] = pbskey
    rows['checktime'] = str(datetime.now())
    rows['qa_mask'] = None
    rows['qa_flux'] = None
    rows['qa_okay'] = None
    for i, rec in enumerate(recipes):
        rows['num'][i] = int(rec.num)
        rows['mjd'][i] = int(rec.mjd)
        rows['plate'][i] = int(rec.plate or 0)
        rows['configid'][i] = str(rec.configid or '')
        rows['designid'][i] = str(rec.designid or '')
        rows['fieldid'][i] = str(rec.fieldid or '')
        rows['planfile'][i] = recipe_file(load, rec.mjd)
        rows['success'][i] = bool(success[i])
    return rows


def ingest_status(rows, expinfo, logger=None):
    """ Load status rows into exposure_status (exposure_pk from expinfo)."""
    from . import apogeedrp
    from ..database import apogeedb
    if len(rows) == 0:
        return
    if expinfo is not None and 'pk' in expinfo.colnames:
        pk = {int(n): int(p) for n, p in zip(expinfo['num'], expinfo['pk'])}
        rows['exposure_pk'] = [pk.get(int(n), 0) for n in rows['num']]
    db = apogeedb.DBSession()
    try:
        apogeedrp.ingest_ap3d_status(db, rows, logger=logger)
    finally:
        db.close()


def _submit(tasks, label, slurmpars, logger):
    """ Submit tasks and wait (one Slurm submission, as runap3d)."""
    from ..utils import slurm as slrm
    slurmpars1 = slurmpars.copy()
    if len(tasks) < slurmpars1.get('ppn', len(tasks)):
        slurmpars1['cpus'] = len(tasks)
    slurmpars1['numpy_num_threads'] = 2
    key, jobid = slrm.submit(tasks, label=label, verbose=True, logger=logger, **slurmpars1)
    slrm.queue_wait(label, key, jobid, sleeptime=60, verbose=True, logger=logger)
    return key


def _task_table(n):
    tasks = np.zeros(n, dtype=np.dtype([('cmd', str, 1000), ('outfile', str, 1000),
                                        ('errfile', str, 1000), ('dir', str, 1000)]))
    return Table(tasks)


def _logfile(load, num, tag, logtime):
    log = load.filename('2D', num=int(num), mjd=str(load.cmjd(int(num)))).replace('2D', tag)
    log = os.path.join(os.path.dirname(log), 'logs', os.path.basename(log))
    log = log.replace('.fits', '_pbs.' + logtime + '.log')
    os.makedirs(os.path.dirname(log), exist_ok=True)
    return log


# --------------------------------------------------------------------------
# The steps
# --------------------------------------------------------------------------
def run2d(load, mjds, slurmpars, clobber=False, logger=None, dryrun=False, submit=None):
    """
    The 2d step: extract the night's exposures into ap1X.

    1. Per night: resolve the recipes (night_recipes) and keep the record.
    2. Select the exposures to extract: recipe.extract with a PSF, and
       (unless clobber) no ap1X with the recipe's extraction key yet.
       Exposures with extract but no PSF get a failed status (missing_input).
    3. One task per exposure: ap2d --num N --psfid P [--modelpsf M] --substeps 2d.
    4. Status: AP2D rows in exposure_status (ap1X present with the key).

    Returns a table of the exposures (num, mjd, psfid, modelpsf, success, ran).
    """
    if logger is None:
        logger = dln.basiclogger()
    submit = _submit if submit is None else submit
    logtime = datetime.now().strftime("%Y%m%d%H%M%S")
    allrec, torun, expinfos = [], [], []
    for mjd in mjds:
        # 1. Resolve the recipes
        recipes, visits, expinfo = night_recipes(load, mjd, logger=logger)
        if len(recipes) == 0:
            logger.info('%s: no exposures' % str(mjd))
            continue
        save_recipes(load, mjd, recipes, '2d', logger=logger)
        if not dryrun:
            ingest_recipes(load, [r for r in recipes if r.extract], '2d', logger=logger)
        expinfos.append(expinfo)
        # 2. Which to extract
        for rec in recipes:
            if not rec.extract:
                continue
            allrec.append(rec)
            if rec.psfid in (None, 0):
                logger.info('%d: no PSF (%s)' % (int(rec.num), rec.reason))
                continue
            if clobber or not extraction_current(load, rec):
                torun.append(rec)
    logger.info('%d exposures to extract (%d with recipes)' % (len(torun), len(allrec)))
    key = 'none'
    # 3. Submit
    if len(torun) > 0 and not dryrun:
        tasks = _task_table(len(torun))
        for i, rec in enumerate(torun):
            log = _logfile(load, rec.num, '2DX', logtime)
            tasks['cmd'][i] = extract_command(rec, load, clobber=clobber)
            tasks['outfile'][i] = log
            tasks['errfile'][i] = log.replace('.log', '.err')
            tasks['dir'][i] = os.path.dirname(log)
        key = submit(tasks, 'ap2d', slurmpars, logger)
    # 4. Status
    success = [extraction_current(load, rec) for rec in allrec]
    ran = set(int(r.num) for r in torun)
    if not dryrun and len(allrec) > 0:
        expinfo = None if not expinfos else Table(np.hstack([np.asarray(e) for e in expinfos]))
        ingest_status(status_rows(load, allrec, 'AP2D', key, success), expinfo, logger=logger)
    out = Table()
    out['num'] = [int(r.num) for r in allrec]
    out['mjd'] = [int(r.mjd) for r in allrec]
    out['psfid'] = [int(r.psfid or 0) for r in allrec]
    out['modelpsf'] = [str(r.modelpsf or '') for r in allrec]
    out['success'] = success
    out['ran'] = [int(r.num) in ran for r in allrec]
    logger.info('2d: %d/%d exposures have their ap1X' % (int(np.sum(success)), len(allrec)))
    return out


def calibration_current(load, rec):
    """ The exposure's ap1D exist with the recipe's calibration key."""
    from ..apred import calib1d
    files = ap1d_files(load, rec.num)
    if not all(os.path.exists(f) for f in files):
        return False
    keys = _keys(files, 'CALBKEY')
    want = calib1d.calibration_key(fluxid=rec.fluxid or 0, waveid=rec.waveid or 0,
                                   fpiid=rec.fpiid or 0, shift=task_shift(rec))
    return all(k == want for k in keys)


def runcalib1d(load, mjds, slurmpars, clobber=False, logger=None, dryrun=False,
               submit=None, pertask=50):
    """
    The calib1d step: write each extracted exposure's ap1D.

    1. Per night, after cal: resolve the recipes again, so the calibration
       part uses the products that were built; keep the record.
    2. Select the exposures: extracted (ap1X with the key), with a waveid,
       and (unless clobber) no ap1D with the recipe's calibration key.
    3. Group them by calibration part; up to ``pertask`` exposures per task.
    4. Status: CALIB1D rows in exposure_status (ap1D present).
    """
    if logger is None:
        logger = dln.basiclogger()
    submit = _submit if submit is None else submit
    logtime = datetime.now().strftime("%Y%m%d%H%M%S")
    allrec, torun, expinfos = [], [], []
    for mjd in mjds:
        recipes, visits, expinfo = night_recipes(load, mjd, logger=logger)
        if len(recipes) == 0:
            continue
        save_recipes(load, mjd, recipes, 'calib1d', logger=logger)
        if not dryrun:
            ingest_recipes(load, [r for r in recipes if r.extract], 'calib1d', logger=logger)
        expinfos.append(expinfo)
        for rec in recipes:
            if not rec.extract:
                continue
            allrec.append(rec)
            if not extraction_current(load, rec):
                logger.info('%d: no current ap1X, not calibrated' % int(rec.num))
                continue
            if rec.waveid in (None, 0):
                logger.info('%d: no wavelength solution (%s)' % (int(rec.num), rec.reason))
                continue
            if clobber or not calibration_current(load, rec):
                torun.append(rec)
    # 3. Groups
    groups = {}
    for rec in torun:
        groups.setdefault(calibration_part(rec), []).append(rec)
    commands = []
    for part, recs in groups.items():
        for k in range(0, len(recs), pertask):
            sub = recs[k:k + pertask]
            commands.append((sub, calib1d_command([r.num for r in sub], sub[0], load)))
    logger.info('%d exposures to calibrate in %d tasks' % (len(torun), len(commands)))
    key = 'none'
    if commands and not dryrun:
        tasks = _task_table(len(commands))
        for i, (sub, cmd) in enumerate(commands):
            log = _logfile(load, sub[0].num, '1DC', logtime)
            tasks['cmd'][i] = cmd
            tasks['outfile'][i] = log
            tasks['errfile'][i] = log.replace('.log', '.err')
            tasks['dir'][i] = os.path.dirname(log)
        key = submit(tasks, 'calib1d', slurmpars, logger)
    success = [all(os.path.exists(f) for f in ap1d_files(load, r.num)) for r in allrec]
    results = {int(r.num): calib1d_result(load, r) for r in allrec}
    if not dryrun and len(allrec) > 0:
        expinfo = None if not expinfos else Table(np.hstack([np.asarray(e) for e in expinfos]))
        ingest_status(status_rows(load, allrec, 'CALIB1D', key, success), expinfo, logger=logger)
        ingest_recipes(load, allrec, 'calib1d', logger=logger, results=results)
    out = Table()
    out['num'] = [int(r.num) for r in allrec]
    out['mjd'] = [int(r.mjd) for r in allrec]
    out['fluxid'] = [int(r.fluxid or 0) for r in allrec]
    out['waveid'] = [str(r.waveid or '') for r in allrec]
    out['fpiid'] = [str(r.fpiid or '') for r in allrec]
    out['shift'] = [str(r.shift_method) for r in allrec]
    out['shift_used'] = [str((results[int(r.num)] or {}).get('shift_used') or '') for r in allrec]
    out['fpisky'] = [np.nan if (results[int(r.num)] or {}).get('fpisky') is None
                     else results[int(r.num)]['fpisky'] for r in allrec]
    out['success'] = success
    logger.info('calib1d: %d/%d exposures have their ap1D' % (int(np.sum(success)), len(allrec)))
    return out


VISIT_PLAN_PREFIXES = ('Plan-',)   # apPlan-*.yaml (visit and sky); not CalPlan/DarkPlan/ExtraPlan


def visit_plan_args(load, mjd, recipes, visits, have_ap1d=None, logger=None):
    """
    The mkplan arguments of the night's visit and sky plans, from the recipes.

    One dict per plan, as make_mjd5_yaml writes them, with the IDs the
    exposures were calibrated with (their recipes) instead of a second
    resolution: psfid and fluxid of the visit's first exposure, its waveid
    and fpiid.  Exposures without an ap1D are left out (and logged); a plan
    with none left is not written.  No cal, dark or extra plans (design
    decision 19).

    Parameters
    ----------
    load : ApLoad
    mjd : int
    recipes : list of recipe.Recipe
    visits : list of recipe.Visit
    have_ap1d : callable, optional
       have_ap1d(recipe) -> bool.  Default: its three ap1D files exist.
    logger : optional

    Returns
    -------
    list of (dict, list of int): the mkplan arguments and the exposures
    left out.
    """
    if logger is None:
        logger = dln.basiclogger()
    if have_ap1d is None:
        have_ap1d = lambda r: all(os.path.exists(f) for f in ap1d_files(load, r.num))
    mjd = int(mjd)
    fps = mjd >= reciperules.FPS_MJD
    byn = {int(r.num): r for r in recipes}
    out = []

    def common(v, ims, rec):
        d = {'apred': str(load.apred), 'telescope': str(load.telescope), 'mjd': mjd,
             'plate': int(v.plate), 'psfid': _int(rec.psfid) or None,
             'fluxid': _int(rec.fluxid) or None, 'ims': [int(n) for n in ims], 'fps': fps}
        if _int(rec.waveid) > 0:
            d['waveid'] = str(rec.waveid)
        return d

    for v in visits:
        ims = [n for n in v.ims if int(n) in byn and have_ap1d(byn[int(n)])]
        left = [int(n) for n in v.ims if int(n) not in ims]
        if left:
            logger.info('Visit %s: no ap1D for %s, left out of the plan' % (v.plate, left))
        if ims:
            rec = byn[int(ims[0])]
            d = common(v, ims, rec)
            if fps:
                d['modelpsf'] = True
                if _int(rec.fpiid) > 0:
                    d['fpi'] = str(rec.fpiid)
                d['configid'] = str(v.configid)
                d['designid'] = str(v.designid)
                d['fieldid'] = str(v.fieldid)
                d['force'] = True
            else:
                if str(v.designid) != 'None':
                    d['designid'] = str(v.designid)
                if str(v.fieldid) != 'None':
                    d['fieldid'] = str(v.fieldid)
            out.append((d, left))
        sky = [n for n in v.sky if int(n) in byn and have_ap1d(byn[int(n)])]
        skyleft = [int(n) for n in v.sky if int(n) not in sky]
        if skyleft:
            logger.info('Visit %s sky: no ap1D for %s, left out' % (v.plate, skyleft))
        if sky:
            rec = byn[int(sky[0])]
            d = common(v, sky, rec)
            d['sky'] = True
            if fps:
                d['modelpsf'] = True
                for k in ('configid', 'designid', 'fieldid'):
                    val = getattr(v, k)
                    d[k] = '0' if val is None or str(val) == '' else str(val)
            out.append((d, skyleft))
    return out


def write_visit_plans(load, mjd, pbskey='', clobber=False, logger=None, dbload=True,
                      recipes=None, visits=None):
    """
    The visit step's plan files for one night, from the recipes (M8).

    1. Resolve the recipes (as calib1d did), unless given.
    2. The plan arguments (visit_plan_args): what the exposures used.
    3. mkplan.mkplan for each plan: the same plan files, apPlateData and
       field directories as today's mkplan.
    4. Load them into the plan table and write log/<obs>/plans/<mjd>.plans.

    Returns the list of plan files.
    """
    from . import mkplan, apogeedrp
    if logger is None:
        logger = dln.basiclogger()
    if recipes is None or visits is None:
        recipes, visits, _ = night_recipes(load, mjd, logger=logger)
    planfiles = []
    for args, left in visit_plan_args(load, mjd, recipes, visits, logger=logger):
        args = dict(args)
        ims, plate = args.pop('ims'), args.pop('plate')
        m, psfid, fluxid = args.pop('mjd'), args.pop('psfid'), args.pop('fluxid')
        try:
            pf = mkplan.mkplan(ims, plate, m, psfid, fluxid, **args, clobber=clobber, logger=logger)
            planfiles.append(pf)
        except Exception:
            logger.exception('Plan of visit %s (%s) failed' % (plate, ims))
    observatory = load.telescope[:3]
    plansdir = os.environ['APOGEE_REDUX'] + '/' + load.apred + '/log/' + observatory + '/plans/'
    os.makedirs(plansdir, exist_ok=True)
    # (a copy: dln.writelines adds the newlines to the list it is given)
    dln.writelines(plansdir + str(mjd) + '.plans', list(planfiles) if planfiles else '')
    if dbload and planfiles:
        apogeedrp.dbload_plans(planfiles, pbskey)
    logger.info('%d visit and sky plan files written for %s' % (len(planfiles), mjd))
    return planfiles


def runvisit(load, mjds, slurmpars, clobber=False, logger=None):
    """
    The visit step: plan files, then ap1dvisit on the visit and sky plans.

    1. Write the visit and sky plan files from the recipes (makeplanfiles
       with visits=True: mkplan --visits, write_visit_plans); no cal, dark
       or extra plans.
    2. Run apred with --flag 100 (ap1dvisit only: the ap1Ds are made by
       calib1d) on the apPlan files, visit and sky; the cal, dark and extra
       plans only extracted, which the 2d step has done.

    Returns (planfiles, chkexp, chkvisit) as makeplanfiles and runapred.
    """
    from . import apogeedrp
    if logger is None:
        logger = dln.basiclogger()
    planfiles = apogeedrp.makeplanfiles(load, mjds, slurmpars, clobber=clobber, logger=logger,
                                        visits=True)
    chkexp, chkvisit = apogeedrp.runapred(load, mjds, slurmpars, clobber=clobber, logger=logger,
                                          flag='100', prefixes=VISIT_PLAN_PREFIXES)
    return planfiles, chkexp, chkvisit
