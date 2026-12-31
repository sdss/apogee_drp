import copy
import numpy as np
import os
import shutil
from glob import glob
import pdb

from dlnpyutils import utils as dln
from ..utils import spectra,yanny,apload,platedata,plan,email,info
from ..database import apogeedb
from .. import dailylsf_enabled
from . import mkplan, check, apogeedrp, masterqa
from sdss_access.path import path
from astropy.io import fits
from astropy.table import Table
from collections import OrderedDict
#from astropy.time import Time
from datetime import datetime
import logging
import slurm
from slurm import queue as pbsqueue
import time

logging.getLogger('matplotlib.font_manager').disabled = True

def lastnightmjd5():
    """ Compute last night's MJD."""
    tnow = Time.now()
    mjdnow = tnow.mjd
    # The Julian day starts at NOON, while MJD starts at midnight
    # For SDSS MJD we add 0.3 days
    mjdnow += 0.3
    # Truncate for MJD5 number
    mjd5now = int(mjdnow)
    # Subtract one for yesterday
    mjd5 = mjd5now-1
    return mjd5


def nextmjd5(observatory,apred='t14'):
    """ Figure out the next MJD to process."""

    # Check MJD5.done in $APOGEE_REDUX/apred/daily/
    dailydir = os.environ['APOGEE_REDUX']+'/'+apred+'/log/'+observatory+'/'
    if os.path.exists(dailydir)==True:
        donefiles = glob(dailydir+'?????.done')
        ndonefiles = len(donefiles)
        if ndonefiles>0:
            mjd5list = [os.path.splitext(os.path.basename(df))[0] for df in donefiles]
            maxmjd5 = np.max(np.array(mjd5list))
            return maxmjd5+1
    # Cannot use MJD5.done files, compute last night's MJD5
    return lastnightmjd5()


def getNextMJD(observatory,apred='daily',mjdrange=None):
    ''' Returns the next MJD to reduce.  Either a list or one. '''
    
    # Grab the MJD from the currentmjd file
    nextfile = os.path.join(os.getenv('APOGEE_REDUX'), apred, 'log', observatory, 'currentmjd')
    f = open(nextfile, 'r')
    mjd = f.read()
    f.close()
    
    # Increment MJD from file by 1
    nextmjd = str(int(mjd) + 1)

    # Check if multiple new MJDs
    datadir = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
    mjdlist = os.listdir(datadir)
    newmjds = [mjd for mjd in mjdlist if mjd >= nextmjd and mjd.isdigit()]
    newmjds.sort()
    
    # Set next mjd or list of next mjds
    finalmjd = [nextmjd] if newmjds == [] else newmjds
    
    # Filter out list based on any MJD range
    if mjdrange is not None:
        start, end = mjdrange.split('-')
        finalmjd = [m for m in finalmjd if m >= start and m <= end]

    return finalmjd


def writeNewMJD(observatory,mjd,apred='daily'):
    ''' Write the new MJD into the currentMJD file. '''

    # write the currentMJD file
    nextfile = os.path.join(os.getenv('APOGEE_REDUX'), apred, 'log', observatory, 'currentmjd')
    f = open(nextfile, 'w')
    f.write(str(mjd))
    f.close()


def summary_email(observatory,apred,mjd5,chkcal,chkexp,chkvisit,chkrv,logfiles=None,debug=False):
    """ Send a summary email."""

    if debug:
        address = 'dnidever@montana.edu'
    else:
        address = 'apogee-pipeline-log@sdss.org'

    subject = 'Daily APOGEE Reduction %s %s %s' % (observatory,apred,mjd5)
    message = """\
              <html>
                <body>
              """
    message += '<b>Daily APOGEE Reduction %s %s %s</b><br>\n' % (observatory,apred,mjd5)
    message += '<p>\n'
    message += '<a href="https://data.sdss.org/sas/sdss5/mwm/apogee/spectro/redux/daily/qa/mjd.html">QA Webpage (MJD List)</a><br> \n'

    # Calibration status
    if chkcal is not None:
        indcal, = np.where(chkcal['success']==True)
        message += '%d/%d calibrations successfully processed<br> \n' % (len(indcal),len(chkcal))
    else:
        message += 'No exposures<br> \n'
    # Exposure status
    if chkexp is not None:
        indexp, = np.where(chkexp['success']==True)
        message += '%d/%d exposures successfully processed<br> \n' % (len(indexp),len(chkexp))
    else:
        message += 'No exposures<br> \n'
    # Visit status
    if chkvisit is not None:
        indvisit, = np.where(chkvisit['success']==True)
        message += '%d/%d visits successfully processed<br> \n' % (len(indvisit),len(chkvisit))
        for i in range(len(chkvisit)):
            message += chkvisit['planfile'][i]+'<br> \n'
    else:
        message += 'No visits<br> \n'

    # RV status
    if chkrv is not None:
        indrv, = np.where(chkrv['success']==True)
        message += '%d/%d RV+visit combination successfully processed<br> \n' % (len(indrv),len(chkrv))
    else:
        message += 'No RVs<br> \n'

    message += """\
                 </p>
                 </body>
               </html>
               """

    # Send the message
    email.send(address,subject,message,files=logfiles)


def run_daily(observatory,mjd5=None,apred=None,alloc='sdss-np',
              qos='sdss-fast',incremental=False,clobber=False,debug=False):
    """
    Perform daily APOGEE data reduction.

    Parameters
    ----------
    observatory : str
       Observatory code, 'apo' or 'lco'.
    mjd5 : int, optional
       MJD number of the night of data to reduce.  Default is to process the next night
          of data.
    apred : str, optional
       APOGEE reduction version.  Default is 'daily'.
    alloc : str, optional
       The slurm partition to use.  Default is 'sdss-np'.
    qos : str, optional
       The type of slurm queue to use.  Default is "sdss-fast".
    incremental : bool, optional
       Perform incremental DRP nightly processing.
    clobber : boolean, optional
       Overwrite any existing files.
    debug : boolean, optional
       For debugging/testing purposes. No email will be sent to the pipeline list.

    Returns
    -------
    Data are processed and output files are created on disk.

    Example
    -------

    run_daily('apo',59640)


    """

    begtime = str(datetime.now())

    telescope = observatory+'25m'
    instrument = {'apo':'apogee-n','lco':'apogee-s'}[observatory]

    nodes = 1
    # Slurm settings
    if alloc == 'sdss-kp':
        shared = False
        ppn = 16
    else:
        shared = True
        ppn = 64
        if qos=='sdss-fast':
            ppn = 25
    walltime = '23:00:00'
    chips = ['a','b','c']

    slurm = {'nodes':nodes, 'alloc':alloc, 'ppn':ppn, 'cpus':ppn, 'qos':qos, 'shared':shared,
             'numpy_num_threads':2,'walltime':walltime,'notification':False}
    
    # No version input, use 'daily'
    if apred is None:
        apred = 'daily'
    # Get software version (git hash)
    gitvers = plan.getgitvers()

    load = apload.ApLoad(apred=apred,telescope=telescope)
    
    # Daily reduction logs directory
    logdir = os.path.join(os.environ['APOGEE_REDUX'],apred,'log',observatory)
    if os.path.exists(logdir)==False:
        os.makedirs(logdir,exist_ok=True)

    # What MJD5 are we doing?
    updatemjdfile = False
    if mjd5 is None:
        # Could get information on which MJDs were processed from database
        # or from $APOGEE_REDUX/daily/log/apo/MJD5.done
        mjd5 = getNextMJD(observatory,apred)
        if len(mjd5)==0:
            print('No more MJDs to reduce')
            return
        else:
            mjd5 = int(mjd5[0])
        updatemjdfile = True
        
    # SDSS-V FPS
    fps = False
    if int(mjd5)>=59556:
        fps = True

    # Make sure the data is there
    mjddatadir = {'apo':os.environ['APOGEE_DATA_N'],
                  'lco':os.environ['APOGEE_DATA_S']}[observatory] + '/'+str(mjd5)
    # check "done" file
    # data/staging/apo/log/mos/61304/transfer-61304.done
    staging_logdir = {'apo':os.environ['APO_STAGING_DATA'],
                      'lco':os.environ['LCO_STAGING_DATA']}[observatory] + '/log/mos/'
    transfer_donefile = os.path.join(staging_logdir,str(mjd5),'transfer-{:d}.done'.format(mjd5))
    #if os.path.exists(mjddatadir)==False:
    if os.path.exists(mjddatadir)==False or os.path.exists(transfer_donefile)==False:
        print('Data for '+str(mjd5)+' has not finished transferring yet')
        return

    # If incremental, check day MJD+3
    if incremental:
        datadir3 = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
        datadir3 += '/'+str(mjd5+3)+'/'
        if os.path.exists(datadir3)==False:
            print('Incremental processing. MJD+3 data not there yet')
            return
        
    # Check if there are apz files to process
    allfiles = os.listdir(mjddatadir)
    apzfiles = [f for f in allfiles if f.endswith('.apz')]  # need apz files
    ## If no data was taken, then there's just a dummy and md5sum file
    #md5sumfile = mjddatadir+'/'+str(mjd5)+'.md5sum'
    #dummyfile = mjddatadir+'/'+str(mjd5)+'.dummy'
    
    if len(apzfiles)==0 and os.path.exists(transfer_donefile):
        print('No data for MJD5='+str(mjd5)+'. Incrementing to next night.')
        writeNewMJD(observatory,mjd5,apred=apred)        
        return
    
    # Set up logging to screen and logfile
    logFormatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s")
    rootLogger = logging.getLogger() 
    while rootLogger.hasHandlers(): # some existing loggers, remove them   
        rootLogger.removeHandler(rootLogger.handlers[0])
    rootLogger = logging.getLogger()
    logtime = datetime.now().strftime("%Y%m%d%H%M%S")     
    logfile = os.path.join(logdir,str(mjd5)+'.'+logtime+'.log')
    if os.path.exists(logfile): os.remove(logfile)
    fileHandler = logging.FileHandler(logfile)
    fileHandler.setFormatter(logFormatter)
    rootLogger.addHandler(fileHandler)
    consoleHandler = logging.StreamHandler()
    consoleHandler.setFormatter(logFormatter)
    rootLogger.addHandler(consoleHandler)
    rootLogger.setLevel(logging.NOTSET)
    
    rootLogger.info('Running daily APOGEE data reduction for '+str(observatory).upper()+' '+str(mjd5)+' '+apred)

    # Initialize the DB connection
    db = apogeedb.DBSession()

    # Check that daily data transfer completed
    # WE ALREADY CHECKED THIS ABOVE!!
    datadir = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
    datadir += '/'+str(mjd5)+'/'
    if os.path.exists(datadir)==False:
        rootLogger.error('Data has not finished transferring yet')
        return

    # Get exposure information and load into database
    rootLogger.info('Getting exposure information')
    expinfo = info.expinfo(observatory=observatory,mjd5=mjd5)
    #expinfo = mkplan.getexpinfo(observatory,mjd5)
    nexp = len(expinfo)
    if nexp==0:
        rootLogger.error('No raw APOGEE files found.')
        return        
    rootLogger.info(str(nexp)+' exposures')
    db.ingest('exposure',expinfo)  # insert into database
    expinfo0 = expinfo.copy()
    expinfo = db.query('exposure',where="mjd=%d and observatory='%s'" % (mjd5,observatory))
    si = np.argsort(expinfo['num'])
    expinfo = expinfo[si]

    # Update the currentmjd file
    if len(expinfo)>0:
        if updatemjdfile is True:
            writeNewMJD(observatory,mjd5,apred=apred)
    

    # Process all exposures through ap3D first
    #-----------------------------------------
    if len(expinfo)>0:
        rootLogger.info('')
        rootLogger.info('--------------------------------')
        rootLogger.info('1) Running AP3D on all exposures')
        rootLogger.info('================================')
        if incremental:
            rootLogger.info('Incremental processing: Running 3D on 4 nights {:d}-{:d}'.format(mjd5,mjd5+3))
            mjds = [mjd5,mjd5+1,mjd5+2,mjd5+3]
        else:
            mjds = [mjd5]
        # The nightly histories first: ap3d reads each exposure's apTrapState
        #  for the chips with a trap model (nights without one in the
        #  calibration index get none), and the apHist1D quick extraction
        #  that every night and chip gets.
        apogeedrp.runhist(load,mjds,slurm,clobber=clobber,logger=rootLogger)
        chk3d = apogeedrp.runap3d(load,mjds,slurm,clobber=clobber,logger=rootLogger)        
    else:
        rootLogger.info('No exposures to process with AP3D')
        chk3d = None

    # Do QA check of the files
    rootLogger.info(' ')
    rootLogger.info('Doing quality checks on all exposures')
    qachk = masterqa.stored_check(load,expinfo['num'],exptypes=expinfo['exptype'],
                                  verbose=True,logger=rootLogger)
    rootLogger.info(' ')

    
    # Run daily calibration files
    #----------------------------
    # First we need to run domeflats and quartzflats so there are apPSF files
    # Then the arclamps
    # Then the FPI exposures last (needs apPSF and apWave files)
    # Only use calibration exposures that have passed the quality assurance checks
    calind, = np.where(((expinfo['exptype']=='DOMEFLAT') | (expinfo['exptype']=='QUARTZFLAT') | 
                        (expinfo['exptype']=='ARCLAMP') | (expinfo['exptype']=='FPI')) &
                       (qachk['okay']==True))
    if len(calind)>0:
        rootLogger.info('')
        rootLogger.info('----------------------------------------')
        rootLogger.info('2) Generating daily calibration products')
        rootLogger.info('========================================')
        # For incremental we need to make the cal products for the three days
        # "in the future".  Just need the arcs but also need the psf+flux for
        # the arcs.
        if incremental:
            mjds = [mjd5+1,mjd5+2,mjd5+3]
            caltypes = ['psf','flux','arcs']
            rootLogger.info('Incremental processing: Running psf/flux/arcs on MJD-MJD+3')
            chkcal = apogeedrp.rundailycals(load,mjds,slurm,caltypes=caltypes,
                                            clobber=clobber,logger=rootLogger)
            rootLogger.info('Incremental processing: Regular daily calibration products')
        # Now make regular daily cals for this night, around the 2d step
        #  (design docs/design/ap2d-stage.md): the PSFs, then every
        #  exposure's ap1X, then the other cals from those ap1X
        chkcal = apogeedrp.rundailycals(load,[mjd5],slurm,caltypes=['psf'],
                                        clobber=clobber,logger=rootLogger)
    else:
        rootLogger.info('No calibration files to run')
        chkcal = None

    # The 2d step: every exposure's ap1X, with the night's recipes
    from apogee_drp.plan import stage2d
    rootLogger.info('')
    rootLogger.info('-------------------------------------')
    rootLogger.info('2b) Extracting the exposures (2d step)')
    rootLogger.info('=====================================')
    chk2d = stage2d.run2d(load,[mjd5],slurm,clobber=clobber,logger=rootLogger)

    # The other daily cals, from the ap1X
    if len(calind)>0:
        cals = ['flux','arcs','dailywave','fpi','dailylsf','telluric']
        if not dailylsf_enabled():
            cals.remove('dailylsf')   # only once DailyLSF is switched on
        chkcal = apogeedrp.rundailycals(load,[mjd5],slurm,caltypes=cals,
                                        clobber=clobber,logger=rootLogger)

    # The calib1d step: every exposure's ap1D
    rootLogger.info('')
    rootLogger.info('-------------------------------------------')
    rootLogger.info('2c) Calibrating the exposures (calib1d step)')
    rootLogger.info('===========================================')
    chk1d = stage2d.runcalib1d(load,[mjd5],slurm,clobber=clobber,logger=rootLogger)


    # Make MJD5 and plan files
    #--------------------------
    # Check that the necessary daily calibration files exist
    rootLogger.info(' ')
    rootLogger.info('--------------------')
    rootLogger.info('3) Making plan files')
    rootLogger.info('====================')
    # Default is to remake the plan files, just in case something changed since
    #  the same thing this was run.  For example, the daily wave crashed and it
    #  tried to use an old multiwave file.  Only the visit and sky plans, from
    #  what the exposures were calibrated with (no cal, dark or extra plans)
    planfiles = apogeedrp.makeplanfiles(load,[mjd5],slurm,clobber=True,logger=rootLogger,
                                        visits=True)
    nplanfiles = len(planfiles)
    # Start entry in daily_status table
    daycat = np.zeros(1,dtype=np.dtype([('mjd',int),('telescope',(str,10)),('nplanfiles',int),
                                        ('nexposures',int),('begtime',(str,50)),('success',bool)]))
    daycat['mjd'] = mjd5
    daycat['telescope'] = telescope
    daycat['nplanfiles'] = len(planfiles)
    daycat['nexposures'] = len(expinfo)
    daycat['begtime'] = begtime
    daycat['success'] = False
    db.ingest('daily_status',daycat)


    # Run APRED on all planfiles
    #---------------------------
    if nplanfiles>0:
        rootLogger.info('')
        rootLogger.info('----------------')
        rootLogger.info('4) Running APRED')
        rootLogger.info('================')
        # ap1dvisit only, on the visit and sky plans (the ap1Ds are calib1d's)
        chkexp,chkvisit = apogeedrp.runapred(load,[mjd5],slurm,clobber=clobber,logger=rootLogger,
                                             flag='100',prefixes=stage2d.VISIT_PLAN_PREFIXES)
    else:
        rootLogger.info('No plan files to run')
        chkexp,chkvisit = None,None

    # Run RV + combination on all stars
    #----------------------------------
    rootLogger.info('')
    rootLogger.info('--------------------------------')
    rootLogger.info('5) Running RV+Visit Combination')
    rootLogger.info('================================')
    chkrv = apogeedrp.runrv(load,[mjd5],slurm,limited=True,clobber=clobber,logger=rootLogger)


    # Create daily and full allVisit/allStar files
    # The QA code needs these
    rootLogger.info('')
    rootLogger.info('-----------------------')
    rootLogger.info('6) Create summary files')
    rootLogger.info('=======================')
    apogeedrp.create_sumfiles(apred,telescope,mjd5)


    # 7) Unified directory structure
    #-------------------------------
    #rootLogger.info('')
    #rootLogger.info('---------------------------------------------')
    #rootLogger.info('7) Generating unified MWM directory structure')
    #rootLogger.info('=============================================')
    #apogeedrp.rununified(load[,mjd5],**kws) 

    
    # 8) Run QA script
    #------------------    
    rootLogger.info('')
    rootLogger.info('--------------')
    rootLogger.info('8) Running QA')
    rootLogger.info('==============')
    apogeedrp.runqa(load,[mjd5],slurm,clobber=clobber,logger=rootLogger)

    # Update daily_status table
    daycat = np.zeros(1,dtype=np.dtype([('pk',int),('mjd',int),('telescope',(str,10)),('nplanfiles',int),
                                        ('nexposures',int),('begtime',(str,50)),('endtime',(str,50)),('success',bool)]))
    daycat['mjd'] = mjd5
    daycat['telescope'] = telescope
    daycat['nplanfiles'] = len(planfiles)
    daycat['nexposures'] = len(expinfo)
    daycat['begtime'] = begtime
    daycat['endtime'] = str(datetime.now())
    daysuccess = True
    if chkvisit is not None:
        daysuccess &= (np.sum(chkvisit['success']==False)==0)
    if chkrv is not None:
        daysuccess &= (np.sum(chkrv['success']==False)==0)
    daycat['success'] = daysuccess
    dayout = db.query('daily_status',where="mjd="+str(mjd5)+" and telescope='"+telescope+"' and begtime='"+begtime+"'")
    daycat['pk'] = dayout['pk'][0]
    db.update('daily_status',daycat)

    rootLogger.info('Daily APOGEE reduction finished for MJD=%d and observatory=%s' % (mjd5,observatory))

    db.close()    # close db session

    # Summary email
    summary_email(observatory,apred,mjd5,chkcal,chkexp,chkvisit,chkrv,logfile,debug=debug)
