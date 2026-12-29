#!/usr/bin/env python
"""The calib1d step: calibrate one exposure's extraction (ap1X) into its ap1D.

The 2d step (``ap2d.extract``) writes the ap1X: the extracted spectra, not
flux-calibrated and without wavelengths.  This module turns one ap1X into
the calibrated ap1D (design: docs/design/ap2d-stage.md, section 4.5):

1. Read the ap1X (three chips) and the exposure's recipe.
2. Divide FLUX and ERROR by the recipe's apFlux, with the arithmetic
   ap2dproc has always used (bad errors stay at BADERR; non-finite flux
   becomes 0 with mask 1), and keep the apFlux array for the FLUXCAL HDU.
3. Take the wavelengths from the base calibration only: the DailyWave or
   apWave (``waveid``), or the apWaveFPI (``fpiid``) for the FPI shift.
   Never from an earlier ap1D, so a rerun gives what a fresh run would.
4. Fit the shift of this exposure, on the flux-calibrated spectra in
   memory: FPI lines (``fpi.fpishift``) or sky lines (``wave.skyshift``).
   A failed shift leaves the wavelengths unshifted, with WSHIFTOK = F.
   With the FPI shift the sky shift is fitted too, as a check: the
   difference FPI - sky (km/s, median over fibers and pixels) goes in
   FPISKY (and FPISKYA/B/C per chip); the wavelengths stay the FPI ones.
5. Write the ap1D (``1D`` layout plus FLUXCAL) atomically, with the
   header cards of the calibration (FLUXFILE, WAVEFILE, FPIFILE, the
   shift) and the new cards RAWFILE, WSHIFT, WSHIFTOK, FPIFLUX, FPISKY,
   CALBKEY.

The extension headers (FLUX, ERROR, MASK from the ap1X; WAVELENGTH,
WAVEPARS, FPITABLE as skycal and fpi1dwavecal wrote them) and the HISTORY
lines are those of today's ap1D, so the files differ from today's only in
the new cards, FLUXCAL and, by ~1e-7 relative, FLUX and ERROR (the
division now starts from the float32 ap1X).

``run`` does one exposure.  ``ap2d.ap2d`` (the plan-file shim) calls it
for each frame of a plan; the calib1d driver (M6) will call it per
exposure from the recipes.
"""

import os
import hashlib
import numpy as np
from astropy.io import fits, ascii
from astropy.table import Table

from .. import datamodel as dm
from ..datamodel.frame import ChipFrame
from ..utils import plan
from . import wave, fpi
from .ap2d import BADERR, errout, write_atomic

CHIPS = ['a','b','c']
LEADSTR = 'AP2D: '      # the HISTORY prefix of the flux calibration, as ap2dproc

# FPI fibers (rows of the ap1D) and the "lit" threshold of the FPI test
# (ap2d.py, the FPI-flux check after the frame loop)
FPI_ROWS = {'apo25m':[75,225], 'lco25m':[87,218]}
FPI_MINFLUX = 20.0      # median chip-b FPI-fiber flux per read; ~65 when lit

# The shift methods
SHIFTS = ('fpi','sky','none','auto')

CLIGHT = 299792.458     # km/s


def _rget(recipe,key,default=None):
    """ A recipe value, from a dict or an object with attributes (plan.recipe.Recipe)."""
    if recipe is None:
        return default
    if isinstance(recipe,dict):
        val = recipe.get(key,default)
    else:
        val = getattr(recipe,key,default)
    return default if val is None else val


def _id(value):
    """ A calibration ID as an int; 0 for none (None, '', 0, 'none')."""
    if value is None:
        return 0
    if isinstance(value,str):
        value = value.strip().strip("'")
        if value.lower() in ('','none','null'):
            return 0
    return int(value)


def calibration_key(fluxid=0,waveid=0,fpiid=0,shift='none',responseid=0):
    """ A short hash of the calibration part of a recipe (CALBKEY card).

    A rerun recalibrates an exposure only when this changes.
    """
    text = 'fluxid={:d};waveid={:d};fpiid={:d};shift={:s};responseid={:d}'.format(
        _id(fluxid),_id(waveid),_id(fpiid),str(shift),_id(responseid))
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def ap1x_files(num,load,indir=None):
    """ The three ap1X file names of an exposure (chips a, b, c)."""
    files = load.filename('1X',num=num,chip=CHIPS)
    files = [files[ch] for ch in CHIPS]
    if indir is not None:
        files = [os.path.join(indir,os.path.basename(f)) for f in files]
    return files


def ap1d_files(num,load,outdir=None):
    """ The three ap1D file names of an exposure (chips a, b, c).

    ApLoad gives the .fits.fz or .fits file that exists, else the name of
    a new file (.fits.fz when 1D is in ApLoad.fz_write).
    """
    files = load.filename('1D',num=num,chip=CHIPS)
    files = [files[ch] for ch in CHIPS]
    if outdir is not None:
        files = [os.path.join(outdir,os.path.basename(f)) for f in files]
    return files


def read_ap1x(num,load,indir=None):
    """ Read an exposure's ap1X: a datamodel Frame (chips a, b, c)."""
    files = ap1x_files(num,load,indir=indir)
    missing = [f for f in files if not os.path.exists(f)]
    if len(missing)>0:
        raise FileNotFoundError(' '.join(missing))
    return dm.read_files('1X',files), files


def flux_files(fluxid,load):
    """ The apFlux file of each chip, and the FLUXFILE value (directory/ID8)."""
    files = load.filename('Flux',num=fluxid,chip=CHIPS)
    files = [files[ch] for ch in CHIPS]
    fluxfile = os.path.dirname(files[0])+'/%08d' % int(fluxid)
    return files, fluxfile


def response_files(responseid,load):
    """ The apResponse file of each chip, and the RESPFILE value (directory/ID8)."""
    files = load.filename('Response',num=responseid,chip=CHIPS)
    files = [files[ch] for ch in CHIPS]
    respfile = os.path.dirname(files[0])+'/%08d' % int(responseid)
    return files, respfile


def flux_calibrate(flux,err,mask,fluxcal,response=None):
    """ Divide one chip's spectra by its apFlux (and multiply by a response).

    The arithmetic of ap2dproc: in float64; errors that were BADERR stay
    BADERR; non-finite flux is set to 0, its error to BADERR and its mask
    to 1; the errors then go through ap2d.errout, and flux and errors are
    returned as float32.

    Parameters
    ----------
    flux, err : ndarray (nfiber, npix)
       The extraction (ap1X).
    mask : ndarray (nfiber, npix)
    fluxcal : ndarray (nfiber, npix)
       The apFlux array.
    response : ndarray (npix), optional
       The apResponse array (not used in production).

    Returns
    -------
    flux, err : ndarray, float32
    mask : ndarray, int16
    """
    flux = np.array(flux,dtype=np.float64)
    err = np.array(err,dtype=np.float64)
    mask = np.array(mask,dtype=np.int16)
    fluxcal = np.asarray(fluxcal)
    flux /= fluxcal
    bderr = (err == BADERR)
    err /= fluxcal
    if np.sum(bderr) > 0:
        err[bderr] = BADERR
    bd = (np.isfinite(flux) == False)
    if np.sum(bd) > 0:
        flux[bd] = 0.
        err[bd] = BADERR
        mask[bd] = 1
    if response is not None:
        response = np.asarray(response).reshape(1,-1)
        bderr = (err == BADERR)
        flux *= response
        err *= response
        if np.sum(bderr) > 0:
            err[bderr] = BADERR
    err = errout(err)
    return flux.astype(np.float32), err.astype(np.float32), mask


def fpi_flux(fluxb,nread,telescope='apo25m'):
    """ The FPI-fiber flux of an exposure, per read (the "FPI lit" test).

    The mean over 13 pixels (about the LSF) of the first 157x13 pixels of
    the two FPI fibers of chip b, median, divided by the number of reads.
    About 65 when the FPI lamp is on; below FPI_MINFLUX (20) it is off.

    Parameters
    ----------
    fluxb : ndarray (300, 2048)
       Flux-calibrated chip-b spectra.
    nread : int
    telescope : str
       apo25m or lco25m (they have different FPI fibers).
    """
    rows = FPI_ROWS['lco25m'] if telescope=='lco25m' else FPI_ROWS['apo25m']
    flux1 = np.asarray(fluxb)[rows,:]
    bflux1 = flux1[:,0:157*13].reshape(2,157,13).mean(axis=2)
    medbflux = np.nanmedian(bflux1)
    return medbflux/nread


def _hdulist(chip,flux,err,mask,header):
    """ One chip as the HDUList ApLoad.ap1D gives (what skyshift and fpishift read)."""
    hdu = fits.HDUList()
    hdu.append(fits.PrimaryHDU(header=header))
    hdu.append(fits.ImageHDU(flux))
    hdu.append(fits.ImageHDU(err))
    hdu.append(fits.ImageHDU(mask))
    return hdu


_SKYLINES = {}
def skylines(skyfile='airglow'):
    """ The sky line list data/skylines/<skyfile>.txt (read once)."""
    if skyfile not in _SKYLINES:
        _SKYLINES[skyfile] = ascii.read(os.environ['APOGEE_DRP_DIR']+'/data/skylines/'+skyfile+'.txt')
    return _SKYLINES[skyfile]


def raw_plugid(load,num):
    """ The plugmap name (e.g. '11463-58770-01') of a plate-era exposure,
    from the NAME card of its raw chip-a header (as mkplan reads it). """
    rawfile = load.filename('R',num=int(num),chip='a')
    if not os.path.exists(rawfile):
        raise FileNotFoundError('no raw file for the plugmap name of exposure '+str(num)+': '+rawfile)
    name = fits.getheader(rawfile,1).get('NAME')
    if not isinstance(name,str) or name.count('-')<1:
        raise ValueError('exposure '+str(num)+': raw header NAME '+repr(name)+' is not a plugmap name')
    return name.strip()


def recipe_sky_rows(recipe,load):
    """ The sky-fiber rows of an exposure from its recipe.

    recipe 'skyrows' if given; all 300 rows for a sky exposure
    (skyfibers 'all'); else wave.sky_rows on a plan-like dict made from
    the recipe (FPS: configid; plates: plate and plugid).  When the recipe
    has no plugid (the recipe resolver does not set it), the plate's
    plugmap name comes from the NAME card of the exposure's raw header, as
    mkplan gets it.

    Returns
    -------
    skyrows : ndarray
    nosky : bool
       True when the configuration has no sky fibers.
    """
    skyrows = _rget(recipe,'skyrows')
    if skyrows is not None:
        return np.asarray(skyrows), len(skyrows)==0
    if _rget(recipe,'skyfibers')=='all' or _rget(recipe,'plan')=='sky':
        return np.arange(300), False
    mjd = int(_rget(recipe,'mjd'))
    fps = mjd > 59556
    p = {'platetype':'normal', 'telescope':load.telescope, 'mjd':mjd,
         'instrument':load.instrument}
    if fps:
        p['plateid'] = _rget(recipe,'configid')
    else:
        p['plateid'] = _rget(recipe,'plate')
        p['plugmap'] = _rget(recipe,'plugid','') or raw_plugid(load,_rget(recipe,'num'))
    return wave.sky_rows(p,load,fps=fps,inst=load.instrument)


def sky_wave_hdus(wavesol,w,load,waveid):
    """ The WAVELENGTH and WAVEPARS HDUs of each chip for a sky-line shift w,
    and the WAVEFILE of each chip, as skycal writes them."""
    waveframe, npoly, allpars, waves, reduxdir = wavesol
    allhdu = wave.save_apWave(wave.shift_wave_pars(allpars,w,npoly=npoly),npoly=npoly)
    out = {}
    for ichip,chip in enumerate(CHIPS):
        if int(waveid) < 100000:
            chipwavefile = reduxdir+'cal/'+load.instrument+'/wave/'+load.prefix+'Wave-%s-%5d.fits' % (chip,waveid)
        else:
            chipwavefile = load.allfile('Wave',num=waveid)
        whdu = allhdu[ichip][2]
        whdu.header['EXTNAME'] = 'WAVELENGTH'
        phdu = allhdu[ichip][1]
        phdu.header['EXTNAME'] = 'WAVEPARS'
        out[chip] = (whdu, phdu, chipwavefile)
    return out


_WAVESOL = {}
def wave_solution(waveid,load):
    """ wave.load_wave_solution of waveid (read once per apred/instrument)."""
    key = (load.apred,load.instrument,int(waveid))
    if key not in _WAVESOL:
        _WAVESOL[key] = wave.load_wave_solution(int(waveid),load,load.apred)
    return _WAVESOL[key]


_FPIWAVE = {}
def fpi_solution(fpiid,load):
    """ fpi.load_fpi_wave of fpiid (read once per apred/instrument)."""
    key = (load.apred,load.instrument,int(fpiid))
    if key not in _FPIWAVE:
        _FPIWAVE[key] = fpi.load_fpi_wave(int(fpiid),load,vers=load.apred,
                                          instrument=load.instrument)
    return _FPIWAVE[key]


def wave_difference(wave1,wave2,step=16):
    """ Median velocity difference wave1 - wave2 (km/s) of one chip.

    Over all fibers and every ``step``-th pixel where both wavelength
    arrays are finite and positive.  None if there are no such pixels.
    """
    w1 = np.asarray(wave1,dtype=float)[:,::step]
    w2 = np.asarray(wave2,dtype=float)[:,::step]
    good = np.isfinite(w1) & np.isfinite(w2) & (w1>0) & (w2>0)
    if not np.any(good):
        return None
    return float(np.median(CLIGHT*(w1[good]-w2[good])/w2[good]))


def fpisky_check(frame,fpiwaves,waveid,skyrows,load,mjd):
    """ The FPI - sky check of an FPI-shifted exposure (design section 4.7).

    Fits the sky-line shift of the same flux-calibrated frame against the
    base solution ``waveid`` and compares the two wavelength arrays.

    Parameters
    ----------
    frame : dict of HDULists
       The flux-calibrated chips (as run() passes them to the shift fits).
    fpiwaves : ndarray (3, 300, 2048)
       The FPI-shifted wavelengths (fpi.fpishift's 'waves').
    waveid : int
       The base wavelength solution (DailyWave or apWave).
    skyrows : ndarray
       Sky-fiber rows.
    load : ApLoad
    mjd : int

    Returns
    -------
    dict
       ok : bool, the sky shift was fitted
       w : the sky-shift parameters (or None)
       chips : list of the per-chip FPI - sky differences (km/s, or None)
       fpisky : the median of the chip values (km/s), or None
       reason : str, why there is no value
    """
    out = {'ok':False,'w':None,'chips':[None,None,None],'fpisky':None,'reason':''}
    if waveid in (None,0) or skyrows is None or len(skyrows)==0:
        out['reason'] = 'no base wavelength solution or no sky fibers'
        return out
    wavesol = wave_solution(waveid,load)
    res = wave.skyshift(frame,skyrows,wavesol[3],skylines(),telescope=load.telescope,
                        mjd=int(mjd),instrument=load.instrument)
    if not res['ok'] or res['w'] is None:
        out['reason'] = 'sky-line fit failed'
        return out
    out['ok'], out['w'] = True, res['w']
    sky = sky_wave_hdus(wavesol,res['w'],load,waveid)
    out['chips'] = [wave_difference(fpiwaves[i],sky[ch][0].data) for i,ch in enumerate(CHIPS)]
    vals = [v for v in out['chips'] if v is not None]
    if len(vals)>0:
        out['fpisky'] = float(np.median(vals))
    else:
        out['reason'] = 'no overlapping wavelengths'
    return out


def run(num,load,recipe,indir=None,outdir=None,shift=None,skyrows=None,
        nosky=False,strict=True,write=True,verbose=False,fpicheck=True):
    """ Calibrate one exposure: its ap1X into its ap1D.

    Parameters
    ----------
    num : int
       Exposure number.
    load : ApLoad
    recipe : dict or plan.recipe.Recipe
       The calibration part: fluxid, waveid, fpiid (0/None for none),
       shift_method ('fpi', 'sky', 'none' or 'auto': FPI if its fibers
       are lit, else sky), mjd; optional responseid; for the sky shift,
       skyrows or what recipe_sky_rows needs (configid / plate and plugid).
    indir : str, optional
       Directory of the ap1X.  Default: the exposures directory (ApLoad).
    outdir : str, optional
       Directory of the ap1D.  Default: the exposures directory.
    shift : str, optional
       Overrides the recipe's shift_method.
    skyrows : ndarray, optional
       Sky-fiber rows (as wave.sky_rows gives them); default from the recipe.
    nosky : bool, optional
       No sky fibers: the sky shift is not fitted (wavelengths unshifted).
    strict : bool, optional
       True (the calib1d step): an ap1D is written only when it can be
       flux-calibrated and given wavelengths (rule 1); otherwise none is
       written and the status says what is missing.  False (the plan-file
       shim): write what today's ap2d writes, e.g. a flux-calibrated ap1D
       without wavelengths for a cal plan.
    write : bool, optional
       Write the ap1D.  Default True.
    verbose : bool, optional
    fpicheck : bool, optional
       With the FPI shift, also fit the sky shift and record FPI - sky
       (fpisky_check).  Default True.

    Returns
    -------
    dict
       status : 'success' or 'missing_input' / 'missing_calibration'
       reason : str
       files : list of str, the ap1D files written
       frame : dict of the three chip HDULists (flux-calibrated, as the
          shift fits saw them)
       shift_used : 'fpi', 'sky' or 'none'
       shift_ok : bool
       fpiflux : float or None
       w : ndarray (4) or None, the sky-line fit
       linestr, use : the sky lines (skyshift), for the QA plots
       fpi : the fpishift result, or None
       fpisky : float or None, FPI - sky (km/s; FPI shift only)
       fpisky_chips : list of the per-chip values
       calbkey : str
    """
    num = int(num)
    fluxid = _id(_rget(recipe,'fluxid'))
    waveid = _id(_rget(recipe,'waveid'))
    fpiid = _id(_rget(recipe,'fpiid'))
    responseid = _id(_rget(recipe,'responseid'))
    if shift is None:
        shift = _rget(recipe,'shift_method','none')
    if shift not in SHIFTS:
        raise ValueError('shift must be one of '+','.join(SHIFTS))
    out = {'status':'success','reason':'','files':[],'frame':None,'shift_used':'none',
           'shift_ok':True,'fpiflux':None,'w':None,'linestr':None,'use':None,'fpi':None,
           'fpisky':None,'fpisky_chips':[None,None,None],
           'calbkey':calibration_key(fluxid,waveid,fpiid,shift,responseid)}

    # 1. The ap1X
    try:
        x, xfiles = read_ap1x(num,load,indir=indir)
    except FileNotFoundError as e:
        out.update(status='missing_input',reason='ap1X not found: '+str(e))
        return out

    # 2. Flux calibration
    if fluxid > 0:
        ffiles, fluxfile = flux_files(fluxid,load)
        missing = [f for f in ffiles if not os.path.exists(f)]
        if len(missing)>0:
            out.update(status='missing_calibration',reason='apFlux not found: '+' '.join(missing))
            return out
    elif strict:
        out.update(status='missing_calibration',reason='no apFlux (fluxid)')
        return out
    if responseid > 0:
        rfiles, respfile = response_files(responseid,load)
    chips = {}
    for ichip,ch in enumerate(CHIPS):
        cx = x.chip(ch) if hasattr(x,'chip') else list(x)[ichip]
        head = cx.header.copy()
        fluxcal = None
        if fluxid > 0:
            fluxcal = fits.getdata(ffiles[ichip])
            response = fits.getdata(rfiles[ichip]) if responseid > 0 else None
            flux, err, mask = flux_calibrate(cx.flux,cx.err,cx.mask,fluxcal,response=response)
            head['HISTORY'] = LEADSTR+'Flux Calibrating the spectra with:'
            head['HISTORY'] = LEADSTR+ffiles[ichip]
            head['FLUXFILE'] = fluxfile,' Flux Calibration file used'
            if responseid > 0:
                head['HISTORY'] = LEADSTR+'Applying response function:'
                head['HISTORY'] = LEADSTR+rfiles[ichip]
                head['RESPFILE'] = respfile,' Response file used'
        else:
            flux, err, mask = cx.flux, cx.err, cx.mask
        chips[ch] = {'x':cx, 'head':head, 'flux':flux, 'err':err, 'mask':mask,
                     'fluxcal':fluxcal}
    frame = {ch:_hdulist(ch,chips[ch]['flux'],chips[ch]['err'],chips[ch]['mask'],
                         chips[ch]['head']) for ch in CHIPS}
    out['frame'] = frame

    # The FPI-fiber flux (the FPI-lit test), when there is an FPI calibration
    if fpiid > 0:
        nread = chips['b']['head'].get('NREAD')
        out['fpiflux'] = float(fpi_flux(chips['b']['flux'],nread,load.telescope))
    if shift == 'auto':
        if fpiid > 0 and out['fpiflux'] >= FPI_MINFLUX:
            shift = 'fpi'
        else:
            shift = 'sky'

    # 3+4. Wavelengths from the base calibration, with this exposure's shift
    wavehdus = None          # chip -> (WAVELENGTH hdu, WAVEPARS hdu, FPITABLE table or None)
    if shift == 'fpi':
        if fpiid <= 0:
            raise ValueError('shift fpi needs an fpiid')
        fpiwave = fpi_solution(fpiid,load)
        res = fpi.fpishift(frame,fpiwave,telescope=load.telescope,verbose=verbose)
        out['fpi'] = res
        wavehdus = {}
        for ichip,ch in enumerate(CHIPS):
            head = chips[ch]['head']
            lincoef = res['lincoefs'][ichip]
            head['HISTORY'] = 'Added wavelengths from FPI cal, fpiid: '+str(fpiid)
            head['FPIMETHD'] = res['method']
            head['FPINPARS'] = len(lincoef)
            for ip,par in enumerate(lincoef):
                head['FPIPAR'+str(ip)] = par
            head['FPIFILE'] = fpiwave['file']
            head['WAVEFILE'] = fpiwave['file']
            head['WAVEHDU'] = 5
            whdu = fits.ImageHDU(res['waves'][ichip,:,:])
            whdu.header['EXTNAME'] = 'WAVELENGTH'
            phdu = fits.ImageHDU(res['chippars'][ichip,:,:])
            phdu.header['EXTNAME'] = 'WAVEPARS'
            wavehdus[ch] = (whdu, phdu, Table(res['linestr'][ichip]))
        out['shift_used'] = 'fpi'
        # The check: the sky shift of the same frame (wavelengths unchanged)
        if fpicheck and waveid > 0 and not nosky:
            if skyrows is None:
                skyrows, nosky = recipe_sky_rows(recipe,load)
            if not nosky:
                mjd = _rget(recipe,'mjd',load.cmjd(num))
                chk = fpisky_check(frame,res['waves'],waveid,skyrows,load,mjd)
                out['fpisky'], out['fpisky_chips'] = chk['fpisky'], chk['chips']
                if chk['fpisky'] is None:
                    print('FPI - sky check for frame ',num,': ',chk['reason'])
                else:
                    print('FPI - sky (km/s) for frame ',num,': %.4f' % chk['fpisky'],
                          ' chips: ',chk['chips'])
    elif waveid > 0:
        wavesol = wave_solution(waveid,load)
        w = np.zeros(4)
        if shift == 'sky' and not nosky:
            if skyrows is None:
                skyrows, nosky = recipe_sky_rows(recipe,load)
        if shift == 'sky' and not nosky:
            mjd = _rget(recipe,'mjd',load.cmjd(num))
            res = wave.skyshift(frame,skyrows,wavesol[3],skylines(),
                                telescope=load.telescope,mjd=int(mjd),
                                instrument=load.instrument)
            out['linestr'], out['use'] = res['linestr'], res['use']
            out['shift_used'] = 'sky'
            if not res['ok']:
                print('Not enough lines to use for frame ',num,' (wavelengths not shifted)')
                out['shift_ok'] = False
            elif res['w'] is None:
                print('Sky-line fit failed for frame ',num,' (wavelengths not shifted)')
                out['shift_ok'] = False
            else:
                w = res['w']
            print('fit parameters: ', w)
        out['w'] = w
        sky = sky_wave_hdus(wavesol,w,load,waveid)
        wavehdus = {}
        for ch in CHIPS:
            head = chips[ch]['head']
            whdu, phdu, chipwavefile = sky[ch]
            head['HISTORY'] = 'Added wavelengths from SKYCAL, waveid: {:08d}'.format(waveid)
            head['HISTORY'] = 'Wavelength shift parameters {:12.5e} {:8.3f} {:8.3f} {:8.3f}'.format(w[0],w[1],w[2],w[3])
            head['WAVEFILE'] = chipwavefile
            head['WAVEHDU'] = 5
            wavehdus[ch] = (whdu, phdu, Table())
    elif strict:
        out.update(status='missing_calibration',reason='no wavelength solution (waveid/fpiid)')
        return out

    # 5. The ap1D
    if not write:
        return out
    files = ap1d_files(num,load,outdir=outdir)
    for ichip,ch in enumerate(CHIPS):
        c = chips[ch]
        head = c['head']
        head['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
        head['APRED'] = (load.apred, 'APOGEE reduction version')
        # New cards
        head['FILETYPE'] = 'APOGEE 1D spectra, calibrated'
        head['RAWFILE'] = (os.path.basename(xfiles[ichip]), 'extraction calibrated (ap1X)')
        head['WSHIFT'] = (out['shift_used'], 'wavelength shift: fpi, sky or none')
        head['WSHIFTOK'] = (bool(out['shift_ok']), 'the shift was fitted')
        if out['fpiflux'] is not None:
            head['FPIFLUX'] = (out['fpiflux'], 'FPI-fiber flux per read, chip b')
        if out['fpisky'] is not None:
            head['FPISKY'] = (round(out['fpisky'],5), 'FPI - sky shift, km/s (median)')
            for ich,cname in enumerate('ABC'):
                if out['fpisky_chips'][ich] is not None:
                    head['FPISKY'+cname] = (round(out['fpisky_chips'][ich],5),
                                            'FPI - sky shift, km/s, chip '+cname.lower())
        head['CALBKEY'] = (out['calbkey'], 'calibration key')
        chip1d = ChipFrame(flux=c['flux'], err=c['err'], mask=c['mask'], header=head)
        for field in ('flux','err','mask'):
            if field in c['x'].io.headers:
                chip1d.io.headers[field] = c['x'].io.headers[field]
        if wavehdus is not None:
            whdu, phdu, fpitable = wavehdus[ch]
            chip1d.wavelength = whdu.data
            chip1d.io.headers['wavelength'] = whdu.header
            chip1d.io.dtypes['wavelength'] = whdu.data.dtype
            chip1d.wcoef = phdu.data.T
            chip1d.io.headers['wcoef'] = phdu.header
            chip1d.io.dtypes['wcoef'] = phdu.data.dtype
            if fpitable is not None:
                chip1d.extra['fpitable'] = fpitable
                if len(fpitable.colnames) > 0:
                    thdu = fits.table_to_hdu(fpitable)
                    thdu.header['EXTNAME'] = 'FPITABLE'
                    chip1d.io.headers['fpitable'] = thdu.header
        if c['fluxcal'] is not None:
            chip1d.extra['fluxcal'] = np.asarray(c['fluxcal'],dtype=np.float32)
        outfile = files[ichip]
        print('Writing ',outfile)
        write_atomic(chip1d,'1D',outfile)
        # Don't leave a file with the other suffix (.fits / .fits.fz)
        other = outfile[:-3] if outfile.endswith('.fz') else outfile+'.fz'
        if os.path.exists(other): os.remove(other)
        out['files'].append(outfile)
    return out
