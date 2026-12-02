# Radial velocity and visit combination code

import os
import copy
import glob
import pdb
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import esutil
import pickle
import yaml
import traceback
from astropy.io import fits
from ..utils import apload, applot, bitmask, spectra, norm, yanny, plan, lsf
from ..utils.apspec import ApSpec
from ..database import apogeedb
from holtztools import plots, html, match, struct
from dlnpyutils import utils as dln
from scipy import interpolate
from scipy.signal import correlate
from scipy.ndimage.filters import median_filter, gaussian_filter
import doppler 
import multiprocessing as mp
from astropy.table import Table, Column
from astropy.time import Time
from apogee_drp.apred import bc, qa


colors = ['r','g','b','c','m','y','k']
chips = ['a','b','c']


def doppler_rv(star,apred,telescope,mjd=None,nres=[5,4.25,3.5],windows=None,tweak=False,
               clobber=False,verbose=False,plot=False,logger=None):
    """
    Run Doppler on one star and perform visit combination.

    Parameters
    ----------
    star : str
       The '2M' star name.
    apred : str
       APOGEE reduction version.
    telescope : str
       APOGEE telescope (apo25m, loc25m, apo1m).
    mjd : int or str
       The final MJD to use for visits and for STARVER.
    nres : array, optional
       Array of sinc widths.  Default is nres=[5,4.25,3.5].
    windows : array, optional
       Array of spectral windows to use.
    tweak : bool, optional
       Have Doppler tweak the continuum with the best-fit template.  Default is False.
    clobber : bool, optional
       Overwrite any existing files (both RV and visit combined).
    verbose : bool, optional
       Verbose output to the screen.
    plot : bool, optional
       Make a plot of spectrum and best-fitting template.
    logger : logger, optional
       A logger for printed output.

    Returns
    -------
    The program outputs Doppler files an apStar combined file to the appropriate
    place specified in the SDSS/APOGEE tree product.

    """

    if logger is None:
        logger = dln.basiclogger()

    snmin = 3
    apstar_vers = 'stars'

    logger.info('Running Doppler and performing visit combination for %s and telescope=%s' % (star,telescope))

    # Get the visit files for this star and telescope
    db = apogeedb.DBSession()
    if mjd is None:
        allvisits = db.query('visit',cols='*',where="apogee_id='"+star+"' and telescope='"+telescope+"' and apred_vers='"+apred+"'")
    else:
        allvisits = db.query('visit',cols='*',where="apogee_id='"+star+"' and telescope='"+telescope+"' and apred_vers='"+apred+"' and mjd<="+str(mjd))
    db.close()
    # No visits
    if len(allvisits)==0:
        logger.info('No visit files found')
        return    
    # Sometimes "field" has leading spaces
    allvisits['field'] = np.char.array(allvisits['field']).strip()
    nallvisits = len(allvisits)
    if nallvisits==0:
        logger.info('No visit files found')
        return
    logger.info('%d visit file(s) found' % nallvisits)
    allvisits = Table(allvisits)
    # Change datatype of VISITFLAG to 64-bit
    allvisits['visitflag'] = allvisits['visitflag'].astype(np.uint64)
    # Add goodvisit column, default to bad
    allvisits['goodvisit'] = False

    # Lower the S/N threshold for faint stars
    # need to fix NaNs
    hmag = np.median(allvisits['hmag'])
    if np.isnan(hmag) or hmag>=14.0:
        snmin = 0.2
        logger.info('H={:}  lowering snmin={:}'.format(hmag,snmin))
        
    # Reset all the RV flags
    starmask = bitmask.StarBitMask()
    rvflags = ['SUSPECT_RV_COMBINATION','SUSPECT_BROAD_LINES','BAD_RV_COMBINATION','RV_REJECT','RV_SUSPECT',
               'MULTIPLE_SUSPECT','RV_FAIL','SUSPECT_ROTATION']
    for c in rvflags:
        allvisits['visitflag'] &= ~starmask.getval(c)
    
    # Get the star version number
    #  this is the largest MJD5 in the FULL list of visits
    if mjd is None:
        starver = str(np.max(allvisits['mjd'].astype(int)))
    else:
        # If MJD is input then use that for STARVER
        starver = str(mjd)
    logger.info('Version='+starver)

    # Output directory
    load = apload.ApLoad(apred=apred,telescope=telescope)
    starfile = load.filename('Star',obj=star)
    stardir = os.path.dirname(starfile)
    try : os.makedirs(os.path.dirname(stardir),exist_ok=True)
    except FileExistsError: pass

    # Initalize star-level summary table
    startype = np.dtype([('apogee_id','U30'),('file','U100'),('uri','U300'),('starver','U50'),('mjdbeg',int),('mjdend',int),
                         ('telescope','U6'),('apred_vers','U50'),('v_apred','U50'),('healpix',int),('snr',float),
                         ('ra',float),('dec',float),('glon',float),('glat',float),
                         ('jmag',float),('jerr',float),('hmag',float),('herr',float),('kmag',float),('kerr',float),
                         ('src_h','U16'),('targ_pmra',float),('targ_pmdec',float),('targ_pm_src','U16'),
                         ('apogee_target1',int),('apogee_target2',int),
                         ('apogee2_target1',int),('apogee2_target2',int),('apogee2_target3',int),('apogee2_target4',int),
                         ('sdss5_target_pks',str,1000),('sdss5_target_catalogids',str,1000),
                         ('sdss5_target_carton_pks',str,1000),('sdss5_target_cartons',str,1000),
                         ('sdss5_target_flagshex',str,1000),('catalogid',int),
                         ('brightneicount',np.int16),('brightneiflag',np.int16),('brightneifluxfrac',np.float32),
                         ('sdss_id',int),('ra_sdss_id',float),('dec_sdss_id',float),('gaia_release',str,10),
                         ('gaia_sourceid',int),('gaia_plx',float),('gaia_plx_error',float),
                         ('gaia_pmra',float),('gaia_pmra_error',float),('gaia_pmdec',float),('gaia_pmdec_error',float),
                         ('gaia_gmag',float),('gaia_gerr',float),('gaia_bpmag',float),('gaia_bperr',float),
                         ('gaia_rpmag',float),('gaia_rperr',float),('sdssv_apogee_target0',int),('firstcarton','U50'),
                         ('cadence','U50'),('program','U50'),('category','U50'),
                         ('targflags','U132'),('nvisits',int),('ngoodvisits',int),('ngoodrvs',int),
                         ('starflag',np.uint64),('starflags','U132'),('andflag',np.uint64),('andflags','U132'),
                         ('vrad',float),('vscatter',float),('verr',float),('vmederr',float),('chisq',float),
                         ('rv_teff',float),('rv_tefferr',float),('rv_logg',float),('rv_loggerr',float),('rv_feh',float),
                         ('rv_feherr',float),('rv_ccpfwhm',float),('rv_autofwhm',float),
                         ('n_components',int),('meanfib',float),('sigfib',float)
                     ])
    gitvers = plan.getgitvers()
    startab = np.zeros(1,dtype=startype)
    startab['apogee_id'] = star
    startab['telescope'] = telescope
    startab['starver'] = starver
    startab['apred_vers'] = apred
    startab['v_apred'] = gitvers
    startab['mjdbeg'] = np.min(allvisits['mjd'].astype(int))
    startab['mjdend'] = np.max(allvisits['mjd'].astype(int))
    startab['healpix'] = -1

    if 'healpix' in allvisits.colnames:
        # Use visit healpix, if it exists
        startab['healpix'] = allvisits['healpix'][0]
    if (startab['healpix'][0] == -1 and 'ra_sdss_id' in allvisits.colnames and
        'dec_sdss_id' in allvisits.colnames and allvisits['ra_sdss_id'][0] > -1 and
        allvisits['dec_sdss_id'][0] > -1):
        # Use ra_sdss_id/dec_sdss_id
        startab['healpix'] = apload.coords2healpix(allvisits['ra_sdss_id'][0],allvisits['dec_sdss_id'][0])

    # This used to be the default until 07/03/2024
    if startab['healpix'][0] == -1:
        logger.info('Using 2MASS-style coordinates to calculate HEALPix')
        startab['healpix'] = apload.obj2healpix(star)    
    startab['nvisits'] = nallvisits
    # Copy data from visit
    tocopy = ['ra','dec','glon','glat','jmag','jerr','hmag','herr','kmag','kerr','src_h','catalogid',
              'sdss_id','gaia_release','gaia_sourceid','gaia_plx','gaia_plx_error','gaia_pmra','gaia_pmra_error',
              'gaia_pmdec','gaia_pmdec_error','gaia_gmag','gaia_gerr','gaia_bpmag',
              'gaia_bperr','gaia_rpmag','gaia_rperr','sdssv_apogee_target0','firstcarton',
              'targflags','sdss5_target_pks','sdss5_target_catalogids','sdss5_target_carton_pks',
              'sdss5_target_cartons','sdss5_target_flagshex','brightneicount','brightneiflag',
              'brightneifluxfrac','ra_sdss_id','dec_sdss_id','sdssv_apogee_target0','cadence',
              'program','category','targflags']    
    for c in tocopy:
        startab[c] = allvisits[c][0]
    startab['targ_pmra'] = allvisits['pmra'][0]
    startab['targ_pmdec'] = allvisits['pmdec'][0]
    startab['targ_pm_src'] = allvisits['pm_src'][0]
    # Initialize some parameters in case RV fails
    startab['ngoodvisits'] = 0
    startab['ngoodrvs'] = 0
    startab['vrad'] = np.nan
    startab['vscatter'] = np.nan
    startab['verr'] = np.nan
    startab['vmederr'] = np.nan
    startab['rv_teff'] = np.nan
    startab['rv_logg'] = np.nan
    startab['rv_feh'] = np.nan
    startab['rv_ccpfwhm'] = np.nan
    startab['rv_autofwhm'] = np.nan
    startab['n_components'] = -1
    if len(allvisits) > 0: meanfib=(allvisits['fiberid']*allvisits['snr']).sum()/allvisits['snr'].sum()
    else: meanfib = 999999.
    if len(allvisits) > 1: sigfib=allvisits['fiberid'].std(ddof=1)
    else: sigfib = 0.
    startab['meanfib'] = meanfib
    startab['sigfib'] = sigfib
    
    # Select good visit spectra
    gd, = np.where(((allvisits['visitflag'] & starmask.badval()) == 0) &
                   (allvisits['snr'] > snmin) )
    # Print out information on bad/excluded visits
    if len(gd)<len(allvisits):
        bd = np.delete(np.arange(len(allvisits)),gd)
        logger.info('BAD/excluded visits ('+str(len(bd))+')')
        logger.info(90*'-')
        logger.info('NUM                   NAME                        SNR     VISITFLAG      VISITFLAGS')
        logger.info(90*'-')
        for i in range(len(bd)):
            name = os.path.basename(allvisits['file'][bd[i]])
            visitflag = allvisits['visitflag'][bd[i]]
            logger.info('{:3d} {:s} {:6.2f} {:8d} {:s}'.format(i+1,name,allvisits['snr'][bd[i]],
                                                               visitflag,starmask.getname(visitflag)))
        logger.info(90*'-')
                        
    # No good visits, but still write to star table
    if len(gd)==0:
        logger.info('No visits passed QA cuts')
        # Add starflag and andflag
        starflag,andflag = np.uint64(0),np.uint64(0)
        for v in allvisits:
            starflag |= v['visitflag'] # bitwise OR
            andflag &= v['visitflag']  # bitwise AND
        starflag |= starmask.getval('RV_FAIL')
        andflag |= starmask.getval('RV_FAIL')
        startab['starflag'] = starflag
        startab['andflag'] = andflag
        allvisits['visitflag'] |= starmask.getval('RV_FAIL')  # flag rv_fail
        allvisits['starver'] = starver
        for i in range(len(allvisits)):
            allvisits['visitflags'][i] = starmask.getname(allvisits['visitflag'][i])
        allvisits['goodvisit'] = False
        # Load star summary information into database
        dbingest(startab,allvisits)
        return
    # Write rows for bad visits in rv_visit table
    if len(gd)<len(allvisits):
        bd = np.delete(np.arange(len(allvisits)),gd)
        badvisits = allvisits[bd]
        badvisits['visitflag'] |= starmask.getval('RV_FAIL')  # flag rv_fail
        badvisits['starver'] = starver
        for i in range(len(badvisits)):
            badvisits['visitflags'][i] = starmask.getname(badvisits['visitflag'][i])
        badvisits['goodvisit'] = False
        logger.info('Updating RV_VISIT table for '+str(len(bd))+' bad visits')
        dbingest(None,badvisits)
        
    logger.info('%d visit(s) passed QA cuts' % len(gd))
    
    # Initialize STARVISITS which will hold all visit-level information
    #   for visits that passed the QA cuts
    starvisits = allvisits[gd].copy()
    nvisits = len(gd)
    del starvisits['created']
    startab['ngoodvisits'] = nvisits   # visits that pass QA cuts
    # Add STARVER
    starvisits['starver'] = starver
    # Flag all visits as RV_FAIL to start with, will remove if they worked okay
    starvisits['visitflag'] |= starmask.getval('RV_FAIL')
    # Initialize visit RV tags
    for col in ['vtype','vrel','vrelerr','vrad','bc','chisq','rv_teff','rv_tefferr','rv_logg','rv_loggerr','rv_feh','rv_feherr']:
        if col == 'vtype':
            starvisits[col] = 0
        else:
            starvisits[col] = np.nan
    for col in ['xcorr_vrel','xcorr_vrelerr','xcorr_vrad','bc','rv_ccpfwhm','rv_autofwhm']:
        starvisits[col] = np.nan

    # Add columns for RV components
    starvisits['n_components'] = -1
    rv_components = Column(name='rv_components',dtype=float,shape=(3,),length=len(starvisits))
    starvisits.add_column(rv_components)
    rvtab = Column(name='rvtab',dtype=Table,length=len(starvisits))
    starvisits.add_column(rvtab)
    starvisits['goodvisit'] = False   #  boolean flag to starvisits that it was used in the combination
    
    # Run Doppler with dorv() on the good visits
    try:
        dopsumstr,dopvisitstr,gaussout = dorv(starvisits,starver,clobber=clobber,verbose=verbose,tweak=tweak,
                                              plot=plot,windows=windows,apstar_vers=apstar_vers,logger=logger)
        logger.info('Doppler completed successfully for {:s}'.format(star))
    except:
        logger.info('Doppler failed for {:s}'.format(star))
        raise
    
    # Now load the Doppler results
    visits = []
    ncomponents = 0
    logger.info('Doppler results and QA')
    logger.info('-----------------------------------------------------------------------------')
    logger.info('NUM        NAME                N_COMPONENTS    VRAD-XCORR_VRAD     VISITFLAGS')
    logger.info('-----------------------------------------------------------------------------')
    for i,(v,g) in enumerate(zip(dopvisitstr,gaussout)) :
        # Match by filename components in case there was an error reading in doppler
        name = os.path.basename(v['filename'])
        if telescope == 'apo1m':
            vind, = np.where( np.char.strip(starvisits['file']).astype(str) == os.path.basename(v['filename'].strip()) )
            if len(vind) == 0:
                # special case for incremental release...yuck
                vind, = np.where( np.char.strip(starvisits['file']).astype(str) == 
                                   os.path.basename(v['filename'].strip()).replace('-r13-','-r12-') )
        else:
            vind, = np.where( starvisits['file']==name )
        if len(vind) > 0:
            vind = vind[0]
        else:
            continue
        visits.append(vind)
        # Remove RV_FAIL that we added above
        starvisits['visitflag'][vind] &= ~starmask.getval('RV_FAIL')
        # Add Doppler outputs
        starvisits['vrel'][vind] = v['vrel']
        starvisits['vrelerr'][vind] = v['vrelerr']
        starvisits['vrad'][vind] = v['vhelio']
        starvisits['xcorr_vrel'][vind] = v['xcorr_vrel']
        starvisits['xcorr_vrelerr'][vind] = v['xcorr_vrelerr']
        starvisits['xcorr_vrad'][vind] = v['xcorr_vhelio']
        starvisits['bc'][vind] = v['bc']
        starvisits['rv_ccpfwhm'][vind] = v['ccpfwhm']
        starvisits['rv_autofwhm'][vind] = v['autofwhm']
        if starvisits['rv_autofwhm'][vind] > 300:
            starvisits['visitflag'][vind] |= starmask.getval('SUSPECT_BROAD_LINES')
        starvisits['chisq'][vind] = v['chisq']
        starvisits['rv_teff'][vind] = v['teff']
        starvisits['rv_tefferr'][vind] = v['tefferr']
        starvisits['rv_logg'][vind] = v['logg']
        starvisits['rv_loggerr'][vind] = v['loggerr']
        starvisits['rv_feh'][vind] = v['feh']
        starvisits['rv_feherr'][vind] = v['feherr']
        if g is None:
            starvisits['n_components'][vind] = 0
        else:
            starvisits['n_components'][vind] = g['N_components']
        if starvisits['n_components'][vind] > 1 :
            starvisits['visitflag'][vind] |= starmask.getval('MULTIPLE_SUSPECT')
            n = len(g['best_fit_parameters'])//3
            gd, = np.where(np.array(g['best_fit_parameters'])[0:n] > 0)
            rv_comp = np.array(g['best_fit_parameters'])[2*n+gd]
            n_rv_comp = np.min([3,len(rv_comp)])
            starvisits[vind]['rv_components'][0:n_rv_comp] = rv_comp[0:n_rv_comp]
        starvisits['rvtab'][vind] = v
        # Flag visits with suspect RVs
        if starvisits['rv_teff'][vind] < 6000:
            bd_diff = 10
            if starvisits['rv_logg'][vind] > 3.8: bd_diff = 20
        else:
            bd_diff = 50
        if (np.abs(starvisits['vrad'][vind]-starvisits['xcorr_vrad'][vind]) > bd_diff) :
            starvisits['visitflag'][vind] |= starmask.getval('RV_REJECT')
        elif (np.isclose(starvisits['vrad'][vind],starvisits['xcorr_vrad'][vind])==False) :
            starvisits['visitflag'][vind] |= starmask.getval('RV_SUSPECT')
        logger.info('{:3d} {:s} {:3d} {:.3f} {:s}'.format(i+1,name,starvisits['n_components'][vind],
                                                          starvisits['vrad'][vind]-starvisits['xcorr_vrad'][vind],
                                                          starmask.getname(starvisits['visitflag'][vind])))
    logger.info('---------------------------------------------------------------------------')

    # Set VISITFLAGS for the visits (successful and failed ones)
    for i in range(len(starvisits)):
        starvisits['visitflags'][i] = starmask.getname(starvisits['visitflag'][i])


    # Compute final star-level values
    #--------------------------------

    # Targeting flags
    #  don't have apogee-1/2 targeting flags implemented yet
    #startab['targflags'] = (bitmask.targflags(apogee_target1,apogee_target2,0,0,survey='apogee')+
    #                        bitmask.targflags(apogee2_target1,apogee2_target2,apogee2_target3,apogee2_target4,survey='apogee2')+
    #                        bitmask.targflags(sdssv_apogee_target0,survey='sdss5'))
    startab['targflags'] = bitmask.targflags(starvisits['sdssv_apogee_target0'][0],0,0,0,survey='sdss5')

    # Make final STARFLAG and ANDFLAG
    starflag = startab['starflag']
    andflag = startab['andflag']
    for v in starvisits:
        starflag |= v['visitflag']
        andflag &= v['visitflag']
    startab['starflags'] = starmask.getname(startab['starflag'])
    startab['andflags'] = starmask.getname(startab['andflag'])

    # Initialize meanfib/sigfib using all good visits
    if len(starvisits) > 1:
        meanfib = (starvisits['fiberid']*starvisits['snr']).sum()/starvisits['snr'].sum()
        sigfib = starvisits['fiberid'].std(ddof=1)
    else:
        meanfib = starvisits['fiberid'][0]
        sigfib = 0.0
    startab['meanfib'] = meanfib
    startab['sigfib'] = sigfib

    # Average Doppler values for this star
    gdvisits = []
    if len(visits)>0:
        visits = np.array(visits)
        gdrv, = np.where((starvisits['visitflag'][visits] & starmask.getval('RV_REJECT')) == 0)
        ngdrv = len(gdrv)
        if ngdrv>0:
            gdvisits = visits[gdrv]
            # Add boolean flag to starvisits that it was used in the combination
            starvisits['goodvisit'][gdvisits] = True
            startab['ngoodrvs'] = ngdrv
            try: startab['n_components'] = starvisits['n_components'][gdvisits].max()
            except: pass
            startab['vrad'] = (starvisits['vrad'][gdvisits]*starvisits['snr'][gdvisits]).sum() / starvisits['snr'][gdvisits].sum()
            if ngdrv>1:
                startab['vscatter'] = starvisits['vrad'][gdvisits].std(ddof=1)
                startab['verr'] = startab['vscatter'][0]/np.sqrt(ngdrv)
                startab['vmederr'] = np.median(starvisits['vrelerr'])
            else:
                startab['vscatter'] = 0.0
                startab['verr'] = starvisits['vrelerr'][gdvisits][0]
                startab['vmederr'] = starvisits['vrelerr'][0]
            startab['chisq'] = dopsumstr['chisq']
            startab['rv_teff'] = dopsumstr['teff']
            startab['rv_tefferr'] = dopsumstr['tefferr']
            startab['rv_logg'] = dopsumstr['logg']
            startab['rv_loggerr'] = dopsumstr['loggerr']
            startab['rv_feh'] = dopsumstr['feh']
            startab['rv_feherr'] = dopsumstr['feherr']
            # Update meanfib/sigfig only using visits with good RVs
            if ngdrv > 1:
                meanfib = (starvisits['fiberid'][gdvisits]*starvisits['snr'][gdvisits]).sum()/starvisits['snr'][gdvisits].sum()
                sigfib = starvisits['fiberid'][gdvisits].std(ddof=1)
            else:
                meanfib = starvisits['fiberid'][gdvisits][0]
                sigfib = 0.0
            startab['meanfib'] = meanfib
            startab['sigfib'] = sigfib
            # Get filename and URI
            outfilenover = load.filename('Star',obj=star)
            outbase = os.path.splitext(os.path.basename(outfilenover))[0]
            outbase += '-'+starver   # add star version
            outdir = os.path.dirname(outfilenover)
            outfile = outdir+'/'+outbase+'.fits'
            if apstar_vers != 'stars' :
                outfile = outfile.replace('/stars/','/'+apstar_vers+'/')
            startab['file'] = os.path.basename(outfile)
            mwm_root = os.environ['MWM_ROOT']
            startab['uri'] = outfile[len(mwm_root)+1:]
        
    # Do the visit combination and write out apStar file
    if len(gdvisits)>0:
        apstar = visitcomb(starvisits[gdvisits],starver,load=load,
                           apstar_vers=apstar_vers,apred=apred,nres=nres,logger=logger)
        startab['snr'] = apstar.header['SNR']
        startab['rv_ccpfwhm'] = apstar.header.get('CCFWHM', np.nan)
        startab['rv_autofwhm'] = apstar.header.get('AUTOFWHM', np.nan)
    else:
        logger.info('No good visits for '+star)
        
    # Load information into the database
    dbingest(startab,starvisits)
        
    # Run QA code to make final plot and HTML page
    qa.apStarPlots(objid=star,apred=apred,telescope=telescope)
    qa.makeStarHTML(objid=star,apred=apred,telescope=telescope) 
    
    return


def dorv(allvisit,starver,obj=None,telescope=None,apred=None,clobber=False,verbose=False,tweak=False,
         plot=False,windows=None,apstar_vers='stars',logger=None,load=None):
    """ Do the Doppler rv jointfit from list of files

    ``load`` may be supplied to read visits from a non-standard layout
    (e.g. public DR17 files, see apred/dr17_rerun.py).
    """

    if logger is None:
        logger = dln.basiclogger()

    if tweak==True:
        suffix = '_tweak'
    else:
        suffix = '_out'
    if obj is None:
        obj = str(allvisit['apogee_id'][0])
    if type(obj) is not str:
        obj = obj.decode('UTF-8')
    if apred is None:
        apred = str(allvisit['apred_vers'][0])
    if telescope is None:
        telescope = str(allvisit['telescope'][0])
    if load is None:
        load = apload.ApLoad(apred=apred,telescope=telescope)
    outfile = load.filename('Star',obj=obj)
    outdir = os.path.dirname(outfile)
    outbase = os.path.splitext(os.path.basename(outfile))[0]
    outbase += '-'+starver  # add star version
    if os.path.exists(outdir)==False:
        os.makedirs(outdir,exist_ok=True)
    if apstar_vers != 'stars':
        outdir = outdir.replace('/stars/','/'+apstar_vers+'/')

    if os.path.exists(outdir+'/'+outbase+suffix+'_doppler.pkl') and not clobber:
        logger.info(obj+' already done')
        fp = open(outdir+'/'+outbase+suffix+'_doppler.pkl','rb')
        try: 
            out = pickle.load(fp)
            sumstr,finalstr,bmodel,specmlist,gout = out
            fp.close()
            return sumstr,finalstr,gout
        except: 
            logger.warning('error loading: '+outbase+suffix+'_doppler.pkl')
            #pass

    speclist = len(allvisit)*[None]
    pixelmask = bitmask.PixelBitMask()
    badval = pixelmask.badval()|pixelmask.getval('SIG_SKYLINE')|pixelmask.getval('LITTROW_GHOST')
    starmask = bitmask.StarBitMask()
    
    # Loop over visits
    for i in range(len(allvisit)):

        # Load all of the visits into doppler Spec1D objects
        if load.telescope == 'apo1m':
            visitfile = load.allfile('Visit',plate=allvisit['plate'][i],mjd=allvisit['mjd'][i],
                                     reduction=allvisit['apogee_id'][i],field=allvisit['field'][i])
        else:
            visitfile = load.allfile('Visit',plate=int(allvisit['plate'][i]),mjd=allvisit['mjd'][i],
                                     fiber=allvisit['fiberid'][i],field=allvisit['field'][i])
        spec = doppler.read(visitfile,badval=badval)

        # Check that we have good pixels to work with
        if np.sum(~spec.mask)==0:
            logger.info('Spectrum {:d} has all pixels masked'.format(i+1))
            spec.snr = 0
            allvisit['snr'][i] = 0
            allvisit['visitflag'][i] += (allvisit['visitflag'][i] | starmask.getval('RV_FAIL'))
            
        if windows is not None :
            # If we have spectral windows to mask, do so here
            for ichip in range(3):
                mask = np.full_like(spec.mask[:,ichip],True)
                gd = []
                for window in windows:
                    gd.extend(np.where((spec.wave[:,ichip] > window[0]) & (spec.wave[:,ichip] < window[1]))[0])
                mask[gd] = False
                spec.mask[:,ichip] |= mask
                
        speclist[i] = spec
        allvisit['bc'][i] = spec.barycorr()
            
    if len(speclist)==0:
        raise Exception('No visit spectra loaded')

   
    # If we have a significant number of low S/N visits, combine first using
    #    barycentric correction only, use that to get an estimate of systemic
    #    velocity, then do RV determination restricting RVs to within 50 km/s
    #    of estimate. This seems to help significant for faint visits
    lowsnr_visits, = np.where(allvisit['snr']<10)
    if (len(lowsnr_visits) > 1) & (len(lowsnr_visits)/len(allvisit) > 0.1):
        logger.info('Lots of low-S/N visits. Running BC jointfit for: '+str(obj))        
        try:
            apstar_bc = visitcomb(allvisit,starver,bconly=True,load=load,write=False,dorvfit=False,apstar_vers=apstar_vers) 
            apstar_bc.setmask(badval)
            spec = doppler.Spec1D(apstar_bc.flux[0,:],err=apstar_bc.err[0,:],bitmask=apstar_bc.bitmask[0,:],
                                  mask=apstar_bc.mask[0,:],wave=apstar_bc.wave,lsfpars=np.array([0]),
                                  lsfsigma=apstar_bc.wave/22500/2.354,instrument='APOGEE',
                                  filename=apstar_bc.filename)
            spec.observatory = 'APO'
            spec.bc = np.nanmean(allvisit['bc'])
            spec.head = fits.Header()
            spec.head['RA'] = np.nanmedian(allvisit['ra'])
            spec.head['DEC'] = np.nanmedian(allvisit['dec'])
            spec.head['DATE-OBS'] = Time(np.nanmedian(allvisit['jd']),format='jd').fits
            spec.head['EXPTIME'] = np.nanmedian(allvisit['exptime'])        
            out = doppler.rv.fit(spec,verbose=verbose,plot=plot,tweak=tweak,maxvel=[-500,500],logger=logger)
            logger.info('BC-combined VREL : {:.3f} km/s'.format(out[0][0]['vrel']))
            rvrange = [out[0][0]['vrel']-50, out[0][0]['vrel']+50]
        except:
            logger.info('  BC jointfit failed')
            traceback.print_exc()
            rvrange = [-500,500]
    elif allvisit['hmag'].max() > 13.5: 
        # If it's faint, restrict to +/- 500 km/s
        rvrange = [-500,500]
    else:
        # Otherwise, restrict to +/ 1000 km/s
        rvrange = [-1000,1000]
    logger.info('RV range = [{:.1f},{:.1f}]'.format(rvrange[0],rvrange[1]))
    logger.info(' ')

    
    # Now do the Doppler jointfit to get RVs
    # Dump empty pickle to stand in case of failure (to prevent redo if not clobber)
    try:
        # Dump empty pickle to stand in case of failure (to prevent redo if not clobber)
        fp = open(outdir+'/'+outbase+suffix+'_doppler.pkl','wb')
        pickle.dump(None,fp)
        fp.close()
        logger.info('Running Doppler jointfit for: {:s}  rvrange:[{:.1f},{:.1f}]  nvisits: {:d}'.format(obj,*rvrange,len(speclist)))
        sumstr,finalstr,bmodel,specmlist,dt = doppler.rv.jointfit(speclist,maxvel=rvrange,verbose=verbose,plot=plot,
                                                                  saveplot=plot,outdir=outdir+'/',tweak=tweak,logger=logger)
        logger.info('Running CCF decomposition for: '+obj)
        gout = gauss_decomp(finalstr,phase='two',filt=True)
        fp = open(outdir+'/'+outbase+suffix+'_doppler.pkl','wb')
        pickle.dump([sumstr,finalstr,bmodel,specmlist,gout],fp)
        fp.close()
        # Making plots
        logger.info('Making plots for :'+obj+' '+outdir)
        try: os.makedirs(outdir+'/plots/',exist_ok=True)
        except: pass
        dop_plot(outdir+'/plots/',outbase,[sumstr,finalstr,bmodel,specmlist],decomp=gout)
    except KeyboardInterrupt: 
        raise
    except ValueError as err:
        logger.error('Exception raised in dorv for: '+obj)
        logger.error("ValueError: {0}".format(err))
        traceback.print_exc()
        return
    except RuntimeError as err:
        logger.error('Exception raised in dorv for: '+obj)
        logger.error("Runtime error: {0}".format(err))
        traceback.print_exc()        
        return
    except :
        raise
        logger.error('Exception raised in dorv for: ', field, obj)
        traceback.print_exc()        
        return
    
    # Return summary RV info, visit RV info, decomp info 
    return sumstr,finalstr,gout


def gaussian(amp, fwhm, mean):
    """ Gaussian as defined by gausspy
    """
    return lambda x: amp * np.exp(-4. * np.log(2) * (x-mean)**2 / fwhm**2)


import gausspy.gp as gp

def gauss_decomp(out,phase='one',alpha1=0.5,alpha2=1.5,thresh=[4,4],plot=None,filt=False) :
    """ Do Gaussian decomposition of CCF using gausspy

        Parameters:
        out : list of dictionaries for each frame, giving x_ccf, ccf, and ccferr
        phase : gausspy paramater
        alpha1 : gausspy parameter
        alpha2 : gausspy parameter for second set of gaussians if phase=='two'
        thresh : gausspy parameter
        plot (str) : if not None, do plot and use as root file name for plot
        filt (bool) : if true, apply filtering to remove components judged to be insignificant
    """
    g = gp.GaussianDecomposer()
    g.set('phase',phase)
    g.set('SNR_thresh',thresh)
    g.set('alpha1',alpha1)
    g.set('alpha2',alpha2)
    gout=[]
    if plot is not None : fig,ax=plots.multi(1,len(out),hspace=0.001,figsize=(6,2+n))
    for i,final in enumerate(out) :
        gd, = np.where(np.isfinite(final['x_ccf']))
        x = final['x_ccf'][gd]
        y = final['ccf'][gd] 
        # high pass filter for better performance
        if filt : final['ccf'][gd]-= gaussian_filter(final['ccf'][gd],50,mode='nearest')
        try : 
            decomp=g.decompose(x,final['ccf'][gd],final['ccferr'][gd])
            n=decomp['N_components']
        except :
            print('Exception in Gaussian decomposition, setting to 0 components')
            n=0
            decomp=None
        if filt and n>0 :
            # remove components if they are within width of brighter component, or <0.25 peak ,
            #   or more than twice as wide, or if primary component is wide
            for j in range(1,n) :
                pars_j = decomp['best_fit_parameters'][j::n]
                for k in range(j) :
                    pars_k = decomp['best_fit_parameters'][k::n]
                    if (pars_j[0]>pars_k[0] and pars_k[0]>0 and 
                                (abs(pars_j[2]-pars_k[2])<abs(pars_j[1])  or 
                                 pars_k[0]<0.25*pars_j[0] or 
                                 abs(pars_j[1])>100 or
                                 np.abs(pars_k[1])>2*np.abs(pars_j[1]) ) ) :
                        decomp['best_fit_parameters'][k] = 0
                        decomp['N_components'] -= 1
                    elif (pars_k[0]>pars_j[0] and pars_j[0]>0 and
                                (abs(pars_j[2]-pars_k[2])<abs(pars_k[1]) or 
                                 pars_j[0]<0.25*pars_k[0] or 
                                 abs(pars_k[1])>100 or
                                 np.abs(pars_j[1])>2*np.abs(pars_k[1]) ) )  :
                        decomp['best_fit_parameters'][j] = 0
                        pars_j = decomp['best_fit_parameters'][j::n]
                        decomp['N_components'] -= 1
                  
        gout.append(decomp)
        if plot is not None:
            plots.plotl(ax[i],final['x_ccf'],final['ccf'])
            ax[i].plot(final['x_ccf'],final['ccferr'],color='r')
            for j in range(n) :
                pars=gout[i]['best_fit_parameters'][j::n]
                ax[i].plot(x,gaussian(*pars)(x))
                if pars[0] > 0 : color='k'
                else : color='r'
                ax[i].text(0.1,0.8-j*0.1,'{:8.1f}{:8.1f}{:8.1f}'.format(*pars),transform=ax[i].transAxes,color=color)
            fig.savefig(plot+'_ccf.png')
    del g
    return gout


def dop_plot(outdir,obj,dopout,decomp=None) :
    """ RV diagnostic plots
    """
    sumstr,finalstr,bmodel,specmlist = dopout

    matplotlib.use('Agg')

    # Character size
    font = {'size': 14}
    matplotlib.rc('font', **font)
    
    n = len(bmodel)
    # Plot final spectra and final models
    # full spectrum
    fig,ax = plots.multi(1,n,hspace=0.001,figsize=(12,4+n))
    ax = np.atleast_1d(ax)
    # windows
    windows = [[15700,15780],[15850,16000],[16700,16930]]
    fig2,ax2 = plots.multi(len(windows),n,hspace=0.001,wspace=0.1,figsize=(14,4+n))
    ax2 = np.atleast_2d(ax2)    
    # continuum
    figc,axc = plots.multi(1,n,hspace=0.001,figsize=(12,4+n))
    axc = np.atleast_1d(axc)

    # Loop over visits
    for i,(mod,spec) in enumerate(zip(bmodel,specmlist)):
        # spec
        ax[i].plot(spec.wave,spec.flux,color='k',linewidth=0.5)
        for iorder in range(3) :
            gd, = np.where(~spec.mask[:,iorder])
            ax[i].plot(spec.wave[gd,iorder],spec.flux[gd,iorder],color='g',linewidth=0.5)
        ax[i].plot(mod.wave,mod.flux,color='r',linewidth=0.5,alpha=0.5)
        ax[i].text(0.02,0.05,'{:s}'.format(str(spec.head['PLATE'])+'-'+str(spec.head['MJD5'])),
                   transform=ax[i].transAxes)
        ax[i].set_ylabel('Flux')
        # spec2
        for iwind,wind in enumerate(windows):
            ax2[i,iwind].plot(spec.wave,spec.flux,color='k')
            for iorder in range(3) :
                gd, = np.where(~spec.mask[:,iorder])
                ax2[i,iwind].plot(spec.wave[gd,iorder],spec.flux[gd,iorder],color='g')
            ax2[i,iwind].plot(mod.wave,mod.flux,color='r',linewidth=0.5)
            ax2[i,iwind].set_xlim(wind[0],wind[1])
            ax2[i,iwind].set_ylim(0.5,1.3)
            ax2[i,iwind].tick_params(axis='x', labelsize=10)
            if iwind == 0:
                ax2[i,iwind].text(0.02,0.05,'{:s}'.format(str(spec.head['PLATE'])+'-'+str(spec.head['MJD5'])),
                                  transform=ax2[i,0].transAxes)
                ax2[i,iwind].set_ylabel('Flux')
            if iwind>0:
                ax2[i,iwind].tick_params(left=False,labelleft=False)
        # cont
        axc[i].plot(spec.wave,spec.flux*spec.cont,color='k',linewidth=0.5)
        axc[i].plot(spec.wave,spec.cont,color='r',linewidth=2)
        axc[i].text(0.98,0.05,'{:d}'.format(spec.head['MJD5']),transform=axc[i].transAxes,
                    fontsize=12,ha='right')
        axc[i].set_ylabel('Flux')
    ax[i].set_xlabel('Wavelength (A)')
    ax2[i,1].set_xlabel('Wavelength (A)')
    axc[i].set_xlabel('Wavelength (A)')
    ax[0].set_title(obj)
    ax2[0,1].set_title(obj)
    axc[0].set_title(obj)
    fig.savefig(outdir+'/'+obj+'_spec.png')
    plt.close()
    fig2.savefig(outdir+'/'+obj+'_spec2.png')
    plt.close()
    figc.savefig(outdir+'/'+obj+'_cont.png')
    plt.close()

    # Plot cross correlation functions with final model
    fig,ax = plots.multi(1,n,hspace=0.001,figsize=(6,2+n))
    ax = np.atleast_1d(ax)
    vmed = np.median(finalstr['vrel'])
    for i,(final,spec) in enumerate(zip(finalstr,specmlist)):
        ax[i].plot(final['x_ccf'],final['ccf'],color='k')
        ax[i].plot(final['x_ccf'],final['ccferr'],color='r')
        ax[i].plot([final['vrel'],final['vrel']],ax[i].get_ylim(),color='g',label='fit RV')
        ax[i].plot([final['xcorr_vrel'],final['xcorr_vrel']],ax[i].get_ylim(),color='r',label='xcorr RV')
        ax[i].text(0.1,0.9,'{:d}'.format(spec.head['MJD5']),transform=ax[i].transAxes)
        ax[i].set_xlim(vmed-200,vmed+200)
        ax[i].legend()
        if decomp is not None :
            try: n=decomp[i]['N_components']
            except: n=0
            if n>0 : n=len(decomp[i]['best_fit_parameters'])//3
            x = final['x_ccf']
            for j in range(n) :
                pars = decomp[i]['best_fit_parameters'][j::n]
                ax[i].plot(x,gaussian(*pars)(x))
                if pars[0] > 0 : color='k'
                else : color='r'
                ax[i].text(0.01,0.8-j*0.1,'{:8.1f}{:8.1f}{:8.1f}'.format(*pars),
                           transform=ax[i].transAxes,color=color,ha='left')
    fig.savefig(outdir+'/'+obj+'_ccf.png')
    plt.close()


from apogee_drp.apred import wave
from apogee_drp.apred import sincint

def visitcomb(allvisit,starver,load=None, apred='r13',telescope='apo25m',nres=[5,4.25,3.5],bconly=False,
              plot=False,write=True,dorvfit=True,apstar_vers='stars',logger=None,
              fit_lsf=True,lsf_options=None):
    """ Combine multiple visits with individual RVs to rest frame sum
    """

    if logger is None:
        logger = dln.basiclogger()

    if load is None: load = apload.ApLoad(apred=apred,telescope=telescope)
    cspeed = 2.99792458e5  # speed of light in km/s

    logger.info('Doing visitcomb for {:s} '.format(allvisit['apogee_id'][0]))

    wnew = norm.apStarWave()  
    nwave = len(wnew)
    nvisit = len(allvisit)

    # initialize array for stack of interpolated spectra
    zeros = np.zeros([nvisit,nwave])
    izeros = np.zeros([nvisit,nwave],dtype=int)
    stack = apload.ApSpec(zeros,err=zeros.copy(),bitmask=izeros,cont=zeros.copy(),
                          sky=zeros.copy(),skyerr=zeros.copy(),telluric=zeros.copy(),telerr=zeros.copy())

    apogee_target1, apogee_target2, apogee_target3 = 0, 0, 0
    apogee2_target1, apogee2_target2, apogee2_target3, apogee2_target4 = 0, 0, 0, 0
    starflag,andflag = np.uint64(0),np.uint64(0)
    starmask = bitmask.StarBitMask()

    lsf_visitfiles = [None] * nvisit
    lsf_shifts = np.full(nvisit, np.nan)

    # Loop over each visit and interpolate to final wavelength grid
    pixelmask = bitmask.PixelBitMask()
    if plot : fig,ax=plots.multi(1,2,hspace=0.001)
    for i,visit in enumerate(allvisit) :

        if bconly: vrel = -visit['bc']
        else: vrel = visit['vrel']

        # Skip if we don't have an RV
        if np.isfinite(vrel) == False : continue

        # Load the visit
        if load.telescope == 'apo1m':
            apvisit = load.apVisit1m(visit['plate'],visit['mjd'],visit['apogee_id'],load=True)
        else:
            apvisit = load.apVisit(int(visit['plate']),visit['mjd'],visit['fiberid'],load=True)

        if fit_lsf:
            if load.telescope == 'apo1m':
                lsf_visitfiles[i] = load.allfile('Visit',plate=visit['plate'],mjd=visit['mjd'],
                                               reduction=visit['apogee_id'])
            else:
                lsf_visitfiles[i] = load.filename('Visit',plate=int(visit['plate']),
                    mjd=visit['mjd'],fiber=visit['fiberid'],field=visit['field'])
            lsf_shifts[i] = vrel

        # Rest-frame wavelengths transformed to this visit spectra
        w = norm.apStarWave()*(1.0+vrel/cspeed)

        # Loop over the chips
        for chip in range(3) :
            # Get the pixel values to interpolate to
            pix = wave.wave2pix(w,apvisit.wave[chip,:])
            gd, = np.where(np.isfinite(pix))

            # Get a smoothed, filtered spectrum to use as replacement for bad values
            cont = gaussian_filter(median_filter(apvisit.flux[chip,:],[501],mode='reflect'),100)
            errcont = gaussian_filter(median_filter(apvisit.err[chip,:],[501],mode='reflect'),100)
            bd, = np.where(apvisit.bitmask[chip,:] & pixelmask.badval())
            if len(bd) > 0: 
                apvisit.flux[chip,bd] = cont[bd] 
                apvisit.err[chip,bd] = errcont[bd] 

            # Load up quantity/error pairs for interpolation
            raw = [[apvisit.flux[chip,:],apvisit.err[chip,:]**2],
                   [apvisit.sky[chip,:],apvisit.skyerr[chip,:]**2],
                   [apvisit.telluric[chip,:],apvisit.telerr[chip,:]**2]]

            # Load up individual mask bits
            for ibit,name in enumerate(pixelmask.name):
                if name != '' and len(np.where(apvisit.bitmask[chip,:]&2**ibit)[0]) > 0:
                    raw.append([np.clip(apvisit.bitmask[chip,:]&2**ibit,None,1),None])

            # Do the sinc interpolation
            out = sincint.sincint(pix[gd],nres[chip],raw)

            # From output flux, get continuum to remove, so that all spectra are
            #   on same scale. We'll later multiply in the median continuum
            flux = out[0][0]
            stack.cont[i,gd] = gaussian_filter(median_filter(flux,[501],mode='reflect'),100)

            # Load interpolated spectra into output stack
            stack.flux[i,gd] = out[0][0] / stack.cont[i,gd]
            stack.err[i,gd] = out[0][1] / stack.cont[i,gd]
            stack.sky[i,gd] = out[1][0]
            stack.skyerr[i,gd] = out[1][1]
            stack.telluric[i,gd] = out[2][0]
            stack.telerr[i,gd] = out[2][1]
            # For mask, set bits where interpolated value is above some threshold
            #   defined for each mask bit
            iout = 3
            for ibit,name in enumerate(pixelmask.name):
                if name != '' and len(np.where(apvisit.bitmask[chip,:]&2**ibit)[0]) > 0:
                    j = np.where(np.abs(out[iout][0]) > pixelmask.maskcontrib[ibit])[0]
                    stack.bitmask[i,gd[j]] |= 2**ibit
                    iout += 1

        # Increase uncertainties for persistence pixels
        bd, = np.where((stack.bitmask[i,:] & pixelmask.getval('PERSIST_HIGH')) > 0)
        if len(bd) > 0: stack.err[i,bd] *= np.sqrt(5)
        bd, = np.where(((stack.bitmask[i,:] & pixelmask.getval('PERSIST_HIGH')) == 0) &
                       ((stack.bitmask[i,:] & pixelmask.getval('PERSIST_MED')) > 0) )
        if len(bd) > 0: stack.err[i,bd] *= np.sqrt(4)
        bd, = np.where(((stack.bitmask[i,:] & pixelmask.getval('PERSIST_HIGH')) == 0) &
                       ((stack.bitmask[i,:] & pixelmask.getval('PERSIST_MED')) == 0) &
                       ((stack.bitmask[i,:] & pixelmask.getval('PERSIST_LOW')) > 0) )
        if len(bd) > 0: stack.err[i,bd] *= np.sqrt(3)
        bd, = np.where((stack.bitmask[i,:] & pixelmask.getval('SIG_SKYLINE')) > 0)
        if len(bd) > 0: stack.err[i,bd] *= np.sqrt(100)

        # downweight spectrum if MTPFLUX_LT_50 bit set
        if visit['visitflag'] & starmask.getval('MTPFLUX_LT_50'):
            stack.err[i,:] *= 3.
        
        if plot:
            ax[0].plot(norm.apStarWave(),stack.flux[i,:])
            ax[1].plot(norm.apStarWave(),stack.flux[i,:]/stack.err[i,:])
            plt.draw()
            pdb.set_trace()

        # Accumulate for header of combined frame. Turn off visit specific RV flags first
        visitflag = visit['visitflag'] & ~starmask.getval('RV_REJECT') & ~starmask.getval('RV_SUSPECT')
        starflag |= visitflag
        andflag &= visitflag
        if visit['survey'] == 'apogee' :
            apogee_target1 |= visit['apogee_target1']
            apogee_target2 |= visit['apogee_target2']
            apogee_target3 |= visit['apogee_target3']
        elif visit['survey'].find('apogee2') >=0  :
            apogee2_target1 |= visit['apogee_target1']
            apogee2_target2 |= visit['apogee_target2'] 
            apogee2_target3 |= visit['apogee_target3']
            try: apogee2_target4 |= visit['apogee_target4']
            except: pass
        elif visit['survey'] == 'apo1m' :
            apogee_target2 |= visit['APOGEE_TARGET2'] 
            apogee2_target2 |= visit['APOGEE_TARGET2'] 
        # MWM target flags?

    # Create final spectrum
    if nvisit>1:
        zeros = np.zeros([nvisit+2,nwave])
        izeros = np.zeros([nvisit+2,nwave],dtype=int)
    else:
        zeros = np.zeros([1,nwave])
        izeros = np.zeros([1,nwave],dtype=int)
    if len(allvisit)==1:
        rvtab = Table(np.vstack(allvisit['rvtab']))
    else:
        rvtab = Table(np.squeeze(np.vstack(allvisit['rvtab'])))
    apstar = apload.ApSpec(zeros,err=zeros.copy(),bitmask=izeros,wave=norm.apStarWave(),
                           sky=zeros.copy(),skyerr=zeros.copy(),telluric=zeros.copy(),telerr=zeros.copy(),
                           cont=zeros.copy(),template=zeros.copy(),rvtab=rvtab)
    apstar.header['CRVAL1'] = norm.logw0
    apstar.header['CDELT1'] = norm.dlogw
    apstar.header['CRPIX1'] = 1
    apstar.header['CTYPE1'] = ('LOG-LINEAR','Logarithmic wavelength scale in subsequent HDU')
    apstar.header['DC-FLAG'] = 1

    # Use the same finite weights for the spectrum and its LSF. Uncovered
    # pixels and RV-rejected visits have zero errors in stack and contribute
    # no weight, rather than an infinite inverse variance.
    from ..utils.resampled_lsf import inverse_variance_weights
    lsf_pixel_weights = inverse_variance_weights(stack.err)
    lsf_pixel_weights[~np.isfinite(stack.flux)] = 0.
    total_weight = lsf_pixel_weights.sum(axis=0)
    cont = np.ma.median(np.ma.array(stack.cont, mask=lsf_pixel_weights == 0),axis=0).filled(np.nan)
    clean_flux = np.where(np.isfinite(stack.flux),stack.flux,0.)
    apstar.flux[0,:] = np.divide(np.sum(clean_flux*lsf_pixel_weights,axis=0),total_weight,
        out=np.full(nwave,np.nan),where=total_weight>0) * cont
    apstar.err[0,:] = np.sqrt(np.divide(1.,total_weight,
        out=np.full(nwave,np.nan),where=total_weight>0)) * cont
    apstar.bitmask[0,:] = np.bitwise_and.reduce(stack.bitmask,0)
    apstar.cont[0,:] = cont
    
    # global weighting and individual visits
    if nvisit > 1 :
        # "global" weighted average
        newerr = median_filter(stack.err,[1,100],mode='reflect')
        bd = np.where((stack.bitmask & pixelmask.getval('SIG_SKYLINE')) > 0)
        if len(bd[0]) > 0 : newerr[bd] *= np.sqrt(100)
        lsf_global_weights = inverse_variance_weights(newerr)
        lsf_global_weights[~np.isfinite(stack.flux)] = 0.
        total_global_weight = lsf_global_weights.sum(axis=0)
        apstar.flux[1,:] = np.divide(np.sum(clean_flux*lsf_global_weights,axis=0),total_global_weight,
            out=np.full(nwave,np.nan),where=total_global_weight>0) * cont
        apstar.err[1,:] = np.sqrt(np.divide(1.,total_global_weight,
            out=np.full(nwave,np.nan),where=total_global_weight>0)) * cont

        # Individual visits
        apstar.flux[2:,:] = stack.flux * stack.cont
        apstar.err[2:,:] = stack.err * stack.cont
        apstar.bitmask[2:,:] = stack.bitmask
        apstar.sky[2:,:] = stack.sky
        apstar.skyerr[2:,:] = stack.skyerr
        apstar.telluric[2:,:] = stack.telluric
        apstar.telerr[2:,:] = stack.telerr
        
    # Get object-level information
    objdata = Table(np.zeros(1,dtype=allvisit.dtype))
    tocopy = ['apogee_id','sdss_id','sdssv_apogee_target0','catalogid','firstcarton',
              'cadence','program','category','gaia_sourceid','gaia_release','src_h']
    for c in tocopy:
        objdata[c] = allvisit[c][0]
    # NaNs are not allowed in FITS headers        
    dcols = ['ra','dec','glon','glat','jmag','jerr','hmag','herr',
             'kmag','kerr','gaia_plx','gaia_plx_error','gaia_pmra','gaia_pmra_error',
             'gaia_pmdec','gaia_pmdec_error','gaia_gmag','gaia_gerr','gaia_bpmag',
             'gaia_bperr','gaia_rpmag','gaia_rperr','catalogid']
    for c in dcols:
        val = allvisit[c].max()
        if np.isfinite(val)==False:
            val = 'nan'
            del objdata[c]
            objdata[c] = val
        else:
            objdata[c] = val
    # Populate header
    apstar.header['OBJID'] = (allvisit['apogee_id'][0], 'APOGEE object name')
    apstar.header['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
    apstar.header['APRED'] = (apred, 'APOGEE reduction version')
    apstar.header['STARVER'] = (starver, 'apStar version')
    apstar.header['HEALPIX'] = ( apload.obj2healpix(allvisit['apogee_id'][0]), 'HEALPix location')
    try :apstar.header['SNR'] = (np.nanmedian(apstar.flux[0,:]/apstar.err[0,:]), 'Median S/N per apStar pixel')
    except :apstar.header['SNR'] = (0., 'Median S/N per apStar pixel')
    apstar.header['RA'] = (objdata['ra'][0], 'right ascension, deg, J2000')
    apstar.header['DEC'] = (objdata['dec'][0], 'declination, deg, J2000')
    apstar.header['GLON'] = (objdata['glon'][0], 'Galactic longitude')
    apstar.header['GLAT'] = (objdata['glat'][0], 'Galactic latitude')
    apstar.header['JMAG'] = (objdata['jmag'][0], '2MASS J magnitude')
    apstar.header['JERR'] = (objdata['jerr'][0], '2MASS J magnitude uncertainty')
    apstar.header['HMAG'] = (objdata['hmag'][0], '2MASS H magnitude')
    apstar.header['HERR'] = (objdata['herr'][0], '2MASS H magnitude uncertainty')
    apstar.header['KMAG'] = (objdata['kmag'][0], '2MASS K magnitude')
    apstar.header['KERR'] = (objdata['kerr'][0], '2MASS K magnitude uncertainty')
    try: apstar.header['SRC_H'] = (objdata['src_h'][0], 'source of H magnitude')
    except KeyError: pass

    # SDSS-V info
    apstar.header['CATID'] = (objdata['catalogid'][0], 'SDSS-V catalog ID')
    apstar.header['SDSSID'] = (objdata['sdss_id'][0], 'SDSS_ID')
    apstar.header['SVTARG0'] = (objdata['sdssv_apogee_target0'][0], 'SDSS-V APG targeting bitmask')
    apstar.header['CARTON1'] = (objdata['firstcarton'][0], 'SDSS-V firstcarton')
    apstar.header['CADENCE'] = (objdata['cadence'][0], 'SDSS-V target cadence')
    apstar.header['PROGRAM'] = (objdata['program'][0], 'SDSS-V target program')
    apstar.header['CATEGORY'] = (objdata['category'][0], 'SDSS-V target category')    
    apstar.header['GSRCID'] = (objdata['gaia_sourceid'][0], 'Gaia Source ID')
    apstar.header['GRELEASE'] = (objdata['gaia_release'][0], 'Gaia Data Release')
    apstar.header['PLX'] = (objdata['gaia_plx'][0], 'Gaia parallax')    
    apstar.header['EPLX'] = (objdata['gaia_plx_error'][0], 'Gaia parallax uncertainty')
    apstar.header['PMRA'] = (objdata['gaia_pmra'][0], 'Gaia proper motion in RA')
    apstar.header['EPMRA'] = (objdata['gaia_pmra_error'][0], 'Gaia proper motion in RA uncertainty')
    apstar.header['PMDEC'] = (objdata['gaia_pmdec'][0], 'Gaia proper motion in DEC')
    apstar.header['EPMDEC'] = (objdata['gaia_pmdec_error'][0], 'Gaia proper motion in DEC uncertainty')
    apstar.header['GMAG'] = (objdata['gaia_gmag'][0], 'Gaia G magnitude')
    apstar.header['GERR'] = (objdata['gaia_gerr'][0], 'Gaia G magnitude uncertainty')
    apstar.header['BPMAG'] = (objdata['gaia_bpmag'][0], 'Gaia Bp magnitude')
    apstar.header['BPERR'] = (objdata['gaia_bperr'][0], 'Gaia Bp magnitude uncertainty')
    apstar.header['RPMAG'] = (objdata['gaia_rpmag'][0], 'Gaia Rp magnitude')
    apstar.header['RPERR'] = (objdata['gaia_rperr'][0], 'Gaia Rp magnitude uncertainty')
    apstar.header['APTARG1'] = (apogee_target1, 'APOGEE_TARGET1 targeting flag')
    apstar.header['APTARG2'] = (apogee_target2, 'APOGEE_TARGET2 targeting flag')
    apstar.header['APTARG3'] = (apogee_target3, 'APOGEE_TARGET3 targeting flag')
    apstar.header['AP2TARG1'] = (apogee2_target1, 'APOGEE2_TARGET1 targeting flag')
    apstar.header['AP2TARG2'] = (apogee2_target2, 'APOGEE2_TARGET2 targeting flag')
    apstar.header['AP2TARG3'] = (apogee2_target3, 'APOGEE2_TARGET3 targeting flag')
    apstar.header['AP2TARG4'] = (apogee2_target4, 'APOGEE2_TARGET4 targeting flag')
    apstar.header['NVISITS'] = (len(allvisit), 'Number of visit spectra combined flag')
    apstar.header['STARFLAG'] = (starflag,'bitwise OR of individual visit starflags')
    apstar.header['ANDFLAG'] = (andflag,'bitwise AND of individual visit starflags')

    try: apstar.header['N_COMP'] = (allvisit['n_components'].max(),'Maximum number of components in RV CCFs')
    except: pass
    vrad = (allvisit['vrad']*allvisit['snr']).sum() / allvisit['snr'].sum()
    if np.isfinite(vrad)==False: vrad = 'NaN'
    apstar.header['VRAD'] = (vrad,'S/N weighted mean barycentric RV')
    vscatter = allvisit['vrad'].std(ddof=1)
    if np.isfinite(vscatter)==False: vscatter = 'NaN'
    if len(allvisit) > 1:
        apstar.header['vscatter'] = (vscatter, 'standard deviation of visit RVs')
        verr = vscatter/np.sqrt(len(allvisit))
    else:
        apstar.header['VSCATTER'] = ('NaN', 'standard deviation of visit RVs')
        verr = allvisit['vrelerr'][0]

    # This was used in DR17
    #verr = np.sqrt((allvisit['vrelerr']**2*allvisit['snr']**2).sum() / (allvisit['snr']**2).sum())
    #apstar.header['VERR'] = (verr,'weighted error in VRAD')

    apstar.header['VERR'] = (verr,'standard error in VRAD')
    apstar.header['VERR_MED'] = (np.median(allvisit['vrelerr']),'median error in visit VRAD')
    
    rv_teff = allvisit['rv_teff'].max()
    if np.isfinite(rv_teff)==False: rv_teff = 'NaN'
    apstar.header['RV_TEFF'] = (rv_teff,'Effective temperature from RV fit')
    rv_logg = allvisit['rv_logg'].max()
    if np.isfinite(rv_logg)==False: rv_logg = 'NaN'
    apstar.header['RV_LOGG'] = (rv_logg,'Surface gravity from RV fit')
    rv_feh = allvisit['rv_feh'].max()
    if np.isfinite(rv_feh)==False: rv_feh = 'NaN'
    apstar.header['RV_FEH'] = (rv_feh,'Metallicity from RV fit')

    if len(allvisit) > 0: meanfib=(allvisit['fiberid']*allvisit['snr']).sum()/allvisit['snr'].sum()
    else: meanfib = 999999.
    if len(allvisit) > 1: sigfib=allvisit['fiberid'].std(ddof=1)
    else: sigfib = 0.
    apstar.header['MEANFIB'] = (meanfib,'S/N weighted mean fiber number')
    apstar.header['SIGFIB'] = (sigfib,'standard deviation (unweighted) of fiber number')
    apstar.header['NRES'] = ('{:5.2f}{:5.2f}{:5.2f}'.format(*nres),'number of pixels/resolution used for sinc')

    # individual visit information in header
    for i0,visit in enumerate(allvisit) :
        i = i0+1
        apstar.header['SFILE{:d}'.format(i)] = (visit['file'],' Visit #{:d} spectrum file'.format(i))
        apstar.header['DATE{:d}'.format(i)] = (visit['dateobs'], 'DATE-OBS of visit {:d}'.format(i))
        apstar.header['JD{:d}'.format(i)] = (visit['jd'], 'Julian date of visit {:d}'.format(i))
        # hjd = helio_jd(visitstr[i].jd-2400000.0,visitstr[i].ra,visitstr[i].dec)
        #apstar.header['HJD{:d}'.format(i)] = 
        apstar.header['FIBER{:d}'.format(i)] = (visit['fiberid'],' Fiber, visit {:d}'.format(i))
        apstar.header['BC{:d}'.format(i)] = (visit['bc'],' Barycentric correction (km/s), visit {:d}'.format(i))
        visit_chisq = visit['chisq']
        if np.isfinite(visit_chisq)==False: visit_chisq = 'NaN'
        apstar.header['CHISQ{:d}'.format(i)] = (visit_chisq,' Chi-squared fit of Cannon model, visit {:d}'.format(i))
        visit_vrel = visit['vrel']
        visit_vrelerr = visit['vrelerr']
        if np.isfinite(visit_vrel)==False: visit_vrel = 'NaN'
        apstar.header['VREL{:d}'.format(i)] = (visit_vrel,' Doppler shift (km/s) of visit {:d}'.format(i))
        apstar.header['VERR{:d}'.format(i)] = (visit_vrelerr,' RV uncertainty of visit {:d}'.format(i))
        visit_vrad = visit['vrad']
        if np.isfinite(visit_vrad)==False: visit_vrad = 'NaN'
        apstar.header['VRAD{:d}'.format(i)] = (visit_vrad,' Barycentric velocity (km/s), visit {:d}'.format(i))
        apstar.header['SNRVIS{:d}'.format(i)] = (visit['snr'],' Signal/Noise ratio, visit {:d}'.format(i))
        apstar.header['FLAG{:d}'.format(i)] = (visit['visitflag'],' VISITFLAG for visit {:d}'.format(i))
        apstar.header.insert('SFILE{:d}'.format(i),('COMMENT','VISIT {:d} INFORMATION'.format(i)))

    # Fix any NaNs in the header, astropy doesn't allow them
    for k in apstar.header.keys():
        if (k!='HISTORY') and (k!='COMMENT') and (k!='SIMPLE'):
            val = apstar.header.get(k)
            if np.issubdtype(type(val),np.number):
                if np.isnan(val)==True:
                    apstar.header[k] = 'NaN'   # change to string


    # Convert the native calibration through the same sinc resampling, and
    # use the actual (already persistence/sky-adjusted) combination weights.
    if fit_lsf:
        from ..utils.resampled_lsf import build_apstar_lsf_table, inverse_variance_weights
        # RV-rejected visits retain their row but have no valid LSF.
        # Their filenames are needed only to preserve list indexing.
        for i in range(nvisit):
            if lsf_visitfiles[i] is None:
                lsf_visitfiles[i] = str(allvisit['file'][i])
        apstar.lsftab = build_apstar_lsf_table(apstar,lsf_visitfiles,
            lsf_pixel_weights,
            global_weights=(lsf_global_weights if nvisit > 1 else None),
            vrel=lsf_shifts,options=lsf_options)
        apstar.header['LSFMODE'] = ('GLOBAL-GH','Per-flux-row LSFs in HDU8')
        apstar.header['LSFVER'] = 1
        apstar.header['SIGREFIN'] = (bool(np.any(apstar.lsftab['NATIVE_SIGMA_REFINED'])),
                                     'Some native sigma polynomials refined from peaks')
        apstar.header['LSFFILL'] = (bool(np.any(apstar.lsftab['NATIVE_FILLED'])),
                                     'Native LSF includes estimated fibers')
        lsf_warnings = np.flatnonzero(apstar.lsftab['STATUS'] != 'OK')
        if len(lsf_warnings):
            logger.warning('LSF quality flags for flux rows %s; see HDU8 STATUS and MAXERR',
                           apstar.lsftab['ROW'][lsf_warnings].tolist())

    # Do a RV fit just to get a template and normalized spectrum, for plotting
    if dorvfit:
        try:
            apstar.setmask(pixelmask.badval())
            spec = doppler.Spec1D(apstar.flux[0,:],err=apstar.err[0,:],bitmask=apstar.bitmask[0,:],
                                  mask=apstar.mask[0,:],wave=apstar.wave,lsfpars=np.array([0]),
                                  lsfsigma=apstar.wave/22500/2.354,instrument='APOGEE',
                                  filename=apstar.filename)
            out = doppler.rv.jointfit([spec],verbose=False,plot=False,tweak=False,maxvel=[-50,50],logger=logger)
            apstar.cont = out[3][0].flux
            apstar.template = out[2][0].flux
            apstar.header['RV_CHI2'] = (out[1]['chisq'][0],'chisq from Doppler RV fit')
            apstar.header['CCFWHM'] = (out[1]['ccpfwhm'][0],'FWHM of RV CCF of star with template (km/s)')
            apstar.header['AUTOFWHM'] = (out[1]['autofwhm'][0],'FWHM of RV CCF of template with template (km/s)')
            rvtab = Table(out[1])
            gdccf = np.where(np.isfinite(rvtab['x_ccf'][0,:]))[0]
            rvtab['x_ccf'] = rvtab['x_ccf'][:,gdccf]
            rvtab['ccf'] = rvtab['ccf'][:,gdccf]
            rvtab['ccferr'] = rvtab['ccferr'][:,gdccf]
            rvtab['autoccf'] = rvtab['autoccf'][:,gdccf]
            apstar.comb_rvtab = rvtab
        except ValueError as err:
            logger.error('Exception raised in visitcomb RV for: '+str(apstar.header.get('FIELD',''))+' '+str(apstar.header['OBJID']))
            logger.error("ValueError: {0}".format(err))
        except RuntimeError as err:
            logger.error('Exception raised in visitcomb RV for: '+str(apstar.header.get('FIELD',''))+' '+str(apstar.header['OBJID']))
            logger.error("Runtime error: {0}".format(err))
        except: 
            logger.error('Exception raised in visitcomb RV fit for: '+str(apstar.header.get('FIELD',''))+' '+str(apstar.header['OBJID']))
            
    # Write the spectrum to file
    if write:
        outfilenover = load.filename('Star',obj=apstar.header['OBJID'])
        outdir = os.path.dirname(outfilenover)
        outbase = os.path.splitext(os.path.basename(outfilenover))[0]
        outbase += '-'+starver   # add star version
        outfile = outdir+'/'+outbase+'.fits'
        if apstar_vers != 'stars' :
            outfile = outfile.replace('/stars/','/'+apstar_vers+'/')
        outdir = os.path.dirname(outfile)
        try: os.makedirs(os.path.dirname(outfile),exist_ok=True)
        except: pass
        logger.info('Writing apStar file to '+outfile)
        apstar.write(outfile)
        apstar.filename = outfile
        mwm_root = os.environ['MWM_ROOT']
        apstar.uri = outfile[len(mwm_root)+1:]
        # Create symlink no file with no version
        if os.path.exists(outfilenover) or os.path.islink(outfilenover): os.remove(outfilenover)
        os.symlink(os.path.basename(outfile),outfilenover)  # relative path
        

        # Plot
        gd, = np.where((apstar.bitmask[0,:] & (pixelmask.badval()|pixelmask.getval('SIG_SKYLINE'))) == 0)
        fig,ax = plots.multi(1,3,hspace=0.001,figsize=(48,6))
        med = np.nanmedian(apstar.flux[0,:])
        plots.plotl(ax[0],norm.apStarWave(),apstar.flux[0,:],color='k',yr=[0,2*med])
        ax[0].plot(norm.apStarWave()[gd],apstar.flux[0,gd],color='g')
        ax[0].set_ylabel('Flux')
        try:
            ax[1].plot(norm.apStarWave()[gd],apstar.cont[gd],color='g')
            ax[1].set_ylabel('Normalized')
            ax[1].plot(norm.apStarWave(),apstar.template,color='r')
        except: pass
        plots.plotl(ax[2],norm.apStarWave(),apstar.flux[0,:]/apstar.err[0,:],yt='S/N')
        for i in range(3) : ax[i].set_xlim(15100,17000)
        ax[0].set_xlabel('Wavelength')
        fig.savefig(outdir+'/plots/'+outbase+'.png')
        plt.close()
       
        fig,ax=plots.multi(1,1) 
        try:
            ax.plot(rvtab['x_ccf'][0],rvtab['ccf'][0])
            ax.plot(rvtab['x_ccf'][0],rvtab['ccf'][0]/rvtab['ccf'][0].max())
            n=len(rvtab['x_ccf'][0])
            ax.plot(rvtab['x_ccf'][0],rvtab['autoccf'][0])
            ax.text(0.1,0.9,'ccpfwhm: {:8.2f}   autofwhm: {:8.2f}'.format(rvtab['ccpfwhm'][0],
                                                                          rvtab['autofwhm'][0]),transform=ax.transAxes)
        except: pass
        fig.savefig(outdir+'/plots/'+apstar.header['OBJID']+'_autoccf.png')
        plt.close()
        
    # Plot
    if plot: 
        ax[0].plot(norm.apStarWave(),apstar.flux,color='k')
        ax[1].plot(norm.apStarWave(),apstar.flux/apstar.err,color='k')
        plt.draw()
        pdb.set_trace()

    return apstar

def dbingest(startab,starvisits):
    """ Insert the star and visit information into the database."""

    # Open db session
    db = apogeedb.DBSession()
    
    # Load star table
    if startab is not None:
        db.ingest('star',startab)   # load summary information into "star" table

    # Load visit RV information into "rv_visit" table
    #  get star_pk from "star" table
    if starvisits is not None:
        starout = db.query('star',where="apogee_id='"+starvisits['apogee_id'][0]+"' and apred_vers='"+starvisits['apred_vers'][0]+"' "+\
                           "and telescope='"+starvisits['telescope'][0]+"' and starver='"+starvisits['starver'][0]+"'")
        starvisits['star_pk'] = starout['pk'][0]
        # Remove some unnecessary columns (duplicates what's in visit table)
        delcols = ['target_id','objtype','survey', 'field', 'design', 'sdss_id', 'programname',
                   'alt_id', 'location_id', 'glon','glat',
                   'assigned','on_target','valid','cadence','program','category','exptime','nframes',
                   'jmag','jerr', 'herr', 'kmag', 'kerr', 'src_h','pmra', 'pmdec', 'pm_src','apogee_target1',
                   'apogee_target2', 'apogee_target3', 'apogee_target4', 'sdss5_target_pks',
                   'sdss5_target_catalogids', 'sdss5_target_carton_pks', 'sdss5_target_cartons',
                   'sdss5_target_flagshex','brightneicount','brightneiflag','brightneifluxfrac',
                   'ra_sdss_id', 'dec_sdss_id', 'healpix', 'gaia_release',
                   'gaia_sourceid', 'gaia_plx', 'gaia_plx_error', 'gaia_pmra', 'gaia_pmra_error',
                   'gaia_pmdec', 'gaia_pmdec_error', 'gaia_gmag',
                   'gaia_gerr', 'gaia_bpmag', 'gaia_bperr', 'gaia_rpmag', 'gaia_rperr',
                   'sdssv_apogee_target0', 'firstcarton',
                   'targflags', 'created', 'rvtab','too','delta_ra','delta_dec','relflux','mtpflux']
        visits = starvisits.copy()  # make a local copy
        for c in delcols:
            if c in visits.dtype.names:
                del visits[c]
        # Rename columns
        visits['pk'].name = 'visit_pk'
        visits['starver'] = starout['starver'][0]

        db.ingest('rv_visit',np.array(visits))   # Load the visit information into the table  

        # NO, the visit table should not be changed/immutable
        ## Need to update visitflag/visitflags in visit table
        #delcols = ['starver','vtype','vrel','vrelerr','vrad','bc','chisq','rv_teff',
        #           'rv_tefferr','rv_logg','rv_loggerr','rv_feh','rv_feherr',
        #           'xcorr_vrel','xcorr_vrelerr','xcorr_vrad','rv_ccpfwhm','rv_autofwhm',
        #           'n_components','rv_components','rvtab','goodvisit','star_pk']
        #visits = starvisits.copy()
        #for c in delcols:
        #    if c in visits.dtype.names:
        #        del visits[c]
        #db.ingest('visit',np.array(visits))
        
    # Close db session
    db.close()

