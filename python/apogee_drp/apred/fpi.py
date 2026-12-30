
# Software to use the arclamp and FPI data to get improved
# wavelength solution and accurate wavelengths for the FPI lines

# D. Nidever, July 2021

from __future__ import division
from __future__ import print_function
from __future__ import absolute_import
from __future__ import unicode_literals

import copy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
import glob
import pdb
import time
#from functools import wraps
from astropy.io import ascii, fits
#from scipy import signal, interpolate
from scipy.optimize import curve_fit
#from scipy.special import erf, erfc
#from scipy.signal import medfilt, convolve, boxcar
from ..utils import apload, yanny, plan, peakfit, info
from ..plan import mkplan
from ..database import apogeedb
from . import wave
from .. import fpiwave_method
#from holtztools import plots, html
from astropy.table import Table,hstack,vstack
from dlnpyutils import utils as dln, robust, coords
#matplotlib.use('Qt5Agg')
#matplotlib.use('Agg')

chips = ['a','b','c']

def dailyfpiwave(mjd5,observatory='apo',apred='daily',num=None,clobber=False,verbose=True,
                 spectra=None):
    """
    Function to run daily that generates a wavelength solution using a week's worth of
    arclamp data simultaneously fit with "apmultiwavecal" then we use the FPI full-frame exposure
    to get the FPI wavelengths and redo the wavelength solution.

    The FPI exposures are read from ``spectra`` (exposure number -> its a, b, c
    files, as the FPI builder gives them), else from their ap1X, else from
    their ap1D (nights reduced before the ap1X existed).
    """
    from .cal.extraction import uncalibrated_files, read_frame
    def _fpi_files(n):
        if spectra is not None and int(n) in spectra:
            return spectra[int(n)]
        return uncalibrated_files(load,int(n))

    t0 = time.time()

    print('Getting daily FPI wavelengths for MJD='+str(mjd5))
    
    reduxdir = os.environ['APOGEE_REDUX']+'/'+apred+'/'
    datadir = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
    instrument = {'apo':'apogee-n','lco':'apogee-s'}[observatory]
    telescope = observatory+'25m'
    obstag = {'apo':'n','lco':'s'}[observatory]
    load = apload.ApLoad(apred=apred,telescope=telescope)

    # Make daily wavelength solution if it doesn't exist
    wfile = reduxdir+'cal/'+instrument+'/wave/'+load.prefix+'Wave-%s.fits' % str(mjd5)
    if os.path.exists(wfile.replace(load.prefix+'Wave-',load.prefix+'Wave-b-'))==False:
        wave.dailywave(mjd5,observatory=observatory,apred=apred,verbose=verbose)


    # Get exposure information
    if verbose:
        print('Getting exposure information')
    expinfo = info.expinfo(observatory=observatory,mjd5=mjd5)
    nexp = len(expinfo)
    print(nexp,' exposures')
    # Sort them
    si = np.argsort(expinfo['num'])
    expinfo = expinfo[si]


    # Get full frame FPI exposure to use
    fpi, = np.where(expinfo['exptype']=='FPI')
    if num is None:
        if len(fpi)==0:
            raise ValueError('No FPI exposures for MJD='+str(mjd5))
        # Take the first one this night
        fpinum = expinfo['num'][fpi][0]
        # Make sure that the FPI exposure has arclamp exposures at the same dither position?
    else:
        # Check that the input NUM is an FPI exposure
        g, = np.where(expinfo['num']==int(num))
        if len(g)==0:
            raise ValueError(str(num)+' not found')
        if expinfo['exptype'][g][0] != 'FPI':
            raise ValueError(str(num)+' is not a FPI exposure')
        fpinum = int(num)
    print('FPI full-frame exposure ',fpinum)
    fpifiles = _fpi_files(fpinum)
    if fpifiles is None:
        # As before: only needed if its FPILines file is not there yet
        print(load.filename('1D',num=fpinum)+' NOT FOUND')
        fpiframe = None
    else:
        fpiframe = read_frame(fpifiles)
    
    # Load the daily wavelength solution for this night
    daynum = mjd2day(mjd5)
    print('Using ',wfile,' wavelength calibration file')
    wavecal = load._readchip(wfile,'Wave')

    # The wavelength solutions are fit in groups
    #  find the group associated with the FPI
    ftable = wavecal['a'][7].data
    wheader = wavecal['a'][0].header
    nframes = wheader['nframes']
    ngroups = wheader['ngroup']
    mjdframeind, = np.where(ftable['frame'].find(str(daynum)) > -1)
    if len(mjdframeind)==0:
        raise Exception('No frames for MJD='+str(mjd5))

    # Get dither position for all the arclamp exposures and fpi 
    # to make sure there hasn't been a dither shift between them
    # but don't include darks
    
    # Get dithering information for this night
    fileinfo = expinfo   # from the raw files above, also has dithpix
    db = apogeedb.DBSession()
    expinfo = db.query(sql="select * from apogee_drp.exposure where mjd="+str(mjd5)+" and observatory='"+load.observatory+"'")
    db.close()   # close the database connection
    # Without exposure rows for this night (or for the FPI frame), use the
    # raw-file information instead of failing on the empty query result
    if len(expinfo)==0 or np.sum(expinfo['num']==fpinum)==0:
        print('No apogee_drp.exposure rows for MJD='+str(mjd5)+' with the FPI frame, using the raw-file exposure information')
        expinfo = fileinfo
    si = np.argsort(expinfo['num'])
    expinfo = expinfo[si]
    # Loop over the exposures and mark time periods of constant dither position
    expinfo = info.getdithergroups(expinfo)
    #expinfo = Table(expinfo)
    #expinfo['dithergroup'] = -1
    #currentditherpix = expinfo['dithpix'][0]
    #dithergroup = 1
    #for e in range(len(expinfo)):
    #    if np.abs(expinfo['dithpix'][e]-currentditherpix)<0.01:
    #        expinfo['dithergroup'][e] = dithergroup
    #    else:
    #        dithergroup += 1
    #        currentditherpix = expinfo['dithpix'][e]
    #        expinfo['dithergroup'][e] = dithergroup

    # Pick the group closest to the FPI exposure at the same dither period    
    arcdithergroup = np.zeros(len(ftable),int)-1
    ind1,ind2 = dln.match(expinfo['num'],ftable['frame'])    
    if len(ind1)>0:
        arcdithergroup[ind2] = expinfo['dithergroup'][ind1]
    fpiind, = np.where(expinfo['num']==fpinum)
    fpidithergroup = expinfo['dithergroup'][fpiind][0]
    bestind, = np.where(arcdithergroup==fpidithergroup)
    if len(bestind)==0:
        raise ValueError('No arclamp frames in the same dither group as the FPI exposure')
    wgroup = ftable['group'][bestind][0]  # the wavelength group associated with the FPI
    print('Wavelength group ',wgroup,' is associated with the FPI')

    # Get the wavelength solution parameters for this group
    #  allpars has shape [npoly+3*ngroup,300]
    #  the first parameters are the polynomial coefficients, and then
    #  there are three offset values per group [chip1 offset ~ chipgap1, chip2 offset ~ 0, chip3 offset ~ chipgap2]
    npoly = 4
    allpars = wavecal['a'][6].data
    wpars = np.zeros((npoly+3,300),float)
    wpars[0:npoly,:] = allpars[0:npoly,:]
    wpars[npoly:,:] = allpars[npoly+wgroup*3:npoly+(wgroup+1)*3,:]
    # Check for wacky chip offset values
    for ch in range(3):
        choff = wpars[npoly+ch,:]
        med = np.median(choff)
        bd, = np.where(np.abs(choff-med) > 10)
        for j in range(len(bd)):
            print('Fixing chip offset: chip {:2d}  row {:3d}  {:.2f}  median {:.2f}'.format(ch+1,bd[j],choff[bd[j]],med))
            gd, = np.where((np.abs(choff-med) < 10) & (np.abs(np.arange(300)-bd[j]) < 5))
            wpars[npoly+ch,bd[j]] = np.median(choff[gd])
    # Now calculate the 2D wavelength arrays
    waves = np.zeros((3,300,2048),float)
    for row in range(300):
        x = np.zeros([3,2048])
        for ichip,chip in enumerate(chips):
            x[0,:] = np.arange(2048)
            x[1,:] = ichip+1
            x[2,:] = 0
            waves[ichip,row,:] = wave.func_multi_poly(x,*wpars[:,row],npoly=npoly)
            
    # Fit peaks to the full-frame FPI data
    # ------------------------------------
    print(' ')
    print('Fit peaks to the full-frame FPI data')
    print('------------------------------------')
    fpilinesfile = reduxdir+'cal/'+instrument+'/fpi/'+load.prefix+'FPILines-%8d.fits' % fpinum
    if os.path.exists(fpilinesfile) and clobber is False:
        print('Loading previously measured FPI lines for ',fpinum)
        fpilines = Table.read(fpilinesfile)
    else:
        fpilines = fitlines(fpiframe,verbose=verbose)
        # Save the catalog
        print('Writing FPI lines to ',fpilinesfile)
        # cal/<instrument>/fpi/ may not exist yet in a fresh reduction tree
        os.makedirs(os.path.dirname(fpilinesfile),exist_ok=True)
        fpilines.write(fpilinesfile,overwrite=True)
    # write out median numbes of lines per chip
    
    # Determine median wavelength per FPI lines
    # -----------------------------------------
    print(' ')
    print('Determine median wavelength per FPI lines')
    print('-----------------------------------------')
    # Load initial guesses
    #fpipeaksfile = os.environ['APOGEE_DRP_DIR']+'/data/arclines/fpi_peaks.fits'
    fpipeaksfile = os.environ['APOGEE_DRP_DIR']+'/data/arclines/fpi_peaks-'+obstag+'.fits'    
    if os.path.exists(fpipeaksfile):
        fpipeaks = Table.read(fpipeaksfile)
        for c in fpipeaks.colnames: fpipeaks[c].name = c.lower()  # lower case column names
    else:
        print('No initial FPI peaks file found')
        fpipeaks = None
    fpilinestr, fpilines = getfpiwave(fpilines,wpars,fpipeaks)

    # Refit wavelength solutions using FPI lines for each full-frame FPI exposure
    # ---------------------------------------------------------------------------
    print(' ')
    print('Refit wavelength solutions using FPI lines for each full-frame FPI exposure')
    print('--------------------------------------------------------------------------')
    ind, = np.where(expinfo['exptype']=='FPI')
    print(str(len(ind))+' full-frame FPI exposures')    
    if len(ind)>6:
        # only process 6 FPI full-frame exposures per night
        fpiind = ind
        si = np.argsort(expinfo['num'][fpiind])
        pickind = np.concatenate((si[0:3],si[-3:]))
        ind = fpiind[pickind]
        print('Many FPI exposures. Only processing the first and last three.')
    # Loop over the FPI exposures to process
    for i in range(len(ind)):
        fpinum1 = expinfo['num'][ind[i]]     
        print('%d/%d  %d' % (i+1,len(ind),fpinum1))
        fpifiles = _fpi_files(fpinum1)
        if fpifiles is None:
            print(load.filename('1D',num=fpinum1)+' NOT FOUND')
            continue
        fpiframe = read_frame(fpifiles)
        # Check if the file exists already
        fpiwavefile = reduxdir+'cal/'+instrument+'/wave/'+load.prefix+'WaveFPI-%5d-%8d.fits' % (mjd5,fpinum1)
        if load.product_exists('fpi', fpinum1) and clobber==False:
            print(fpiwavefile+' already exists and clobber not set')
            continue
        # 1) Fit peaks to the FPI data
        print('  1) Fit peaks to the FPI data')
        fpilinesfile = reduxdir+'cal/'+instrument+'/fpi/'+load.prefix+'FPILines-%8d.fits' % fpinum1
        if os.path.exists(fpilinesfile) and clobber is False:
            print('  Loading previously measured FPI lines for ',fpinum1)
            fpilines = Table.read(fpilinesfile)
        else:
            fpilines = fitlines(fpiframe,verbose=verbose)
            # Save the catalog
            print('  Writing FPI lines to ',fpilinesfile)
            os.makedirs(os.path.dirname(fpilinesfile),exist_ok=True)
            fpilines.write(fpilinesfile,overwrite=True)
        # Throw out exposures that don't have enough lines detected
        #  this can happen if this isn't actually an FPI exposure
        if len(fpilines)/900 < 50:
            print('No enough lines for this exposure. Skipping this one')
            continue
        # 2) Apply the daily wavelenth solution
        print('  2) Apply the daily wavelength solution for FPI-line identification')
        # These wavelengths are ONLY used to identify which unique FPI line it is
        # NOT for deriving the new wavelength solution
        if 'wave' not in fpilines.colnames:
            fpilines['wave'] = 999999.
            for row in range(300):
                x = np.zeros([3,2048])
                for ichip,chip in enumerate(chips):
                    ind1, = np.where((fpilines['chip']==chip) & (fpilines['row']==row))
                    if len(ind1)>0:
                        x = np.zeros([3,len(ind1)],float)
                        x[0,:] = fpilines['pars'][ind1,1]
                        x[1,:] = ichip+1
                        x[2,:] = 0
                        fpilines['wave'][ind1] = wave.func_multi_poly(x,*wpars[:,row],npoly=npoly)
        # 3) Refit the wavelength solution
        print('  3) Refit the wavelength solution using FPI line wavelengths')
        fpiwcoef,fpiwaves,fpilines = fpiwavesol(fpilinestr,fpilines,wpars)
        # 4) Physical FPI model, if selected (apogee_drp.fpiwave_method)
        #    it replaces the fibers it can solve; the line-by-line solution stays for the rest
        header = {'WAVEMETH':('lines','FPI wavelength method (lines/physical)')}
        if fpiwave_method(observatory)=='physical':
            print('  4) Physical FPI model')
            fpiwcoef,fpiwaves,header = physical_fpiwave(mjd5,observatory,fpilines,fpilinestr,
                                                        wfile.replace('.fits','_lines.fits'),
                                                        fpiwcoef,fpiwaves)

        # Save the results
        #-----------------
        print('  Writing new FPI wavelength information to '+fpiwavefile)
        save_fpiwave(fpiwavefile,mjd5,fpinum1,fpiwcoef,fpiwaves,fpilinestr,fpilines,apred=apred,
                     header=header)
        # table of FPI lines data: chip, gauss center, Gaussian parameters, wavelength, flux
        # wavelength coefficients
        # wavelength array??
        
    print("elapsed: %0.1f sec." % (time.time()-t0))


def fitlines(frame,rows=np.arange(300),chips=['a','b','c'],verbose=False):
    """
    Fit the FPI lines with binned Gaussians.
    frame: FPI full-frame data loaded with load.ap1D().
    """

    # chip loop
    linestr = None
    for ichip,chip in enumerate(chips):
        flux = frame[chip][1].data
        err = frame[chip][2].data
        nfibers,npix = flux.shape
        for f in rows:
            linestr1 = peakfit.peakfit(flux[f,:],err[f,:])
            if linestr1 is not None:
                nlines = len(linestr1)
                linestr1 = Table(linestr1)
                linestr1['row'] = f 
                linestr1['chip'] = chip
                linestr1['expnum'] = 0
                if verbose:
                    print(chip,f,nlines,' lines')
                if linestr is None:
                    linestr = linestr1
                else:
                    linestr = vstack((linestr,linestr1))
            else:
                if verbose:
                    print(chip,f,0,' lines')
                    
    return linestr


def getfpiwave(fpilines,wcoef,fpipeaks,verbose=True):
    """
    Determine median wavelength for the FPI lines
    fpilines: catalog of detected FPI peaks in full-frame image
    wcoef: wavelength solution parameters [7,300]
    fpipeaks: fiducial wavelengths for the unique FPI peaks
    """

    # Prune out lines that had unsuccessful fits
    bd, = np.where(fpilines['success']==False)
    if len(bd)>0:
        if verbose:
            print('Pruning ',len(bd),' FPI lines with unsuccessful Gaussian fits')
        fpilines.remove_rows(bd)

    # Use fpilines
    # Use wavecal to get wavelengths for fpilines
    if verbose:
        print('Calculating initial wavelengths using the wavelength solution')
    fpilines['wave'] = 999999.        # wavelength from the arclamp wavelength solution
    fpilines['linewave'] = 999999.    # median wavelength of the FPI line
    fpilines['lineid'] = -1           # FPI line ID
    #wcoef = wavecal['a'][3].data  # [7,300], same for all three chips
    chipnum = np.zeros(len(fpilines),int)
    for ichip,chip in enumerate(['a','b','c']):
        ind, = np.where(fpilines['chip']==chip)
        chipnum[ind] = ichip
    rowindex = dln.create_index(fpilines['row'])
    for i in range(len(rowindex['num'])):
        row = rowindex['value'][i]
        ind = rowindex['index'][rowindex['lo'][i]:rowindex['hi'][i]+1]
        nind = len(ind)
        x = np.zeros((3,nind),float)
        x[0,:] = fpilines['pars'][ind,1].data
        x[1,:] = chipnum[ind]+1
        x[2,:] = 0
        wpars = wcoef[:,row]
        fpilines['wave'][ind] = wave.func_multi_poly(x,*wpars,npoly=4)

    # Final FPI line table, one row per unique FPI line
    fpilinestr = np.zeros(len(fpipeaks),dtype=np.dtype([('id',int),('chip',str,10),('x',float),('height',float),
                                                        ('flux',float),('wave',float),('wsig',float),('nfiber',int)]))
    fpilinestr['id'] = np.arange(len(fpipeaks))+1
    # chip loop
    #  not entirely necessary, but speeds up the where statements a bit
    for ichip,chip in enumerate(['a','b','c']):
        ind, = np.where(fpipeaks['chip']==chip)
        fpipeaks1 = fpipeaks[ind]
        fpilinestr1 = fpilinestr[ind]
        #wavecal1 = wavecal[chip]
        lineind, = np.where(fpilines['chip']==chip)
        fpilines1 = fpilines[lineind]
        # FPI lines loop
        if verbose:
            print('CHIP   NUM         X       HEIGHT       FLUX        WAVE       WSIG   NFIBER')
        for i in range(len(ind)):
            ind1, = np.where(np.abs(fpipeaks1['wave'][i]-fpilines1['wave']) < 1.0)
            wave1 = np.median(fpilines1['wave'][ind1])
            wsig1 = dln.mad(fpilines1['wave'][ind1].data)
            # outlier rejection
            ind2, = np.where(np.abs(fpilines1['wave']-wave1) < 4*wsig1)
            wave2 = np.median(fpilines1['wave'][ind2])
            wsig2 = dln.mad(fpilines1['wave'][ind2].data)
            fpilinestr1['chip'][i] = chip
            fpilinestr1['x'][i] = np.median(fpilines1['pars'][ind2,1])
            fpilinestr1['height'][i] = np.median(fpilines1['pars'][ind2,0])
            fpilinestr1['flux'][i] = np.median(fpilines1['sumflux'][ind2])
            fpilinestr1['wave'][i] = wave2
            fpilinestr1['wsig'][i] = wsig2
            fpilinestr1['nfiber'][i] = len(ind2)
            # Update the fpilines table
            fpilines1['linewave'][ind2] = wave2
            fpilines1['lineid'][ind2] = fpilinestr1['id'][i]

            if verbose:
                print('%3s %8s %10.4f %11.4f %11.4f %11.4f %8.4f %5d' % (chip,str(i+1)+'/'+str(len(ind)),
                      fpilinestr1['x'][i],fpilinestr1['height'][i],fpilinestr1['flux'][i],
                      fpilinestr1['wave'][i],fpilinestr1['wsig'][i],fpilinestr1['nfiber'][i]))
                
        # stuff back into large structure
        fpilinestr[ind] = fpilinestr1
        fpilines[lineind] = fpilines1

    return fpilinestr, fpilines


def fpiwavesol(fpilinestr,fpilines,wcoef,verbose=True,doplot=False):
    """ 
    Refit wavelength solution using FPI wavelengths
    fpilinestr: information on each unique FPI line
    fpilines: catalog of FPI full-frame line measurements (all fibers)
    wcoef: original arclamp wavelength solution coefficients
    """
    
    # Get the unique FPI line ID and wavelength
    if 'lineid' not in fpilines.colnames:
        fpilines['linewave'] = 999999.
        fpilines['lineid'] = -1
        # chip loop
        #  not entirely necessary, but speeds up the where statements a bit
        for ichip,chip in enumerate(['a','b','c']):
            ind, = np.where(fpilinestr['chip']==chip)  # unique lines for this chip
            fpilinestr1 = fpilinestr[ind]
            lineind, = np.where(fpilines['chip']==chip)
            fpilines1 = fpilines[lineind]
            for i in range(len(ind)):
                ind1, = np.where(np.abs(fpilinestr1['wave'][i]-fpilines1['wave']) < 1.0)
                if len(ind1)>0:
                    fpilines1['linewave'][ind1] = fpilinestr1['wave'][i]
                    fpilines1['lineid'][ind1] = fpilinestr1['id'][i]
            fpilines[lineind] = fpilines1

        # Check for duplicate LineIDs per row
        for i,row in enumerate(np.unique(fpilines['row'])):
            ind, = np.where(fpilines['row']==row)
            index = dln.create_index(fpilines['lineid'][ind].data)
            bad, = np.where(index['num']>1)
            #if len(bad)>0:
            #    print('row: ',row,' nbad: ',len(bad))
            for j,b in enumerate(bad):
                badrow = index['value'][b]
                ind1 = index['index'][index['lo'][b]:index['hi'][b]+1]
                wdiff = fpilines['wave'][ind[ind1]] - fpilines['linewave'][ind[ind1]]
                si = np.argsort(np.abs(wdiff))
                # only keep the first one, set the others to "bad"
                #  the bad ones will be removed below
                fpilines['lineid'][ind[ind1[si[1:]]]] = -1
                fpilines['linewave'][ind[ind1[si[1:]]]] = 999999.
            
    # Prune out lines that had unsuccessful fits or no mean wavelength
    bd, = np.where((fpilines['success']==False) | (fpilines['lineid']==-1))
    if len(bd)>0:
        if verbose:
            print('Pruning ',len(bd),' FPI lines with unsuccessful Gaussian fits or no mean line wavelength')
        fpilines.remove_rows(bd)

    npoly = 4
    # increasing npoly doesn't improve the solution
    # probably because the original wavelength solution had npoly=4

    chipnum = np.zeros(len(fpilines),int)
    for ichip,chip in enumerate(['a','b','c']):
        ind, = np.where(fpilines['chip']==chip)
        chipnum[ind] = ichip

    allpars = np.zeros((npoly+3,300),float)
    allrms = np.zeros(300,float)

    norder = 4
    newwaves = np.zeros((3,300,2048),float)
    newwcoef = np.zeros((3,norder+1,300),float)
    # Rows/chips with no FPI lines (e.g. dead or low-throughput fibers); filled in after the loop
    nolines = np.zeros((3,300),bool)

    for row in np.arange(300):
        # set up independent variable array with pixel, chip, groupid, and dependent variable (wavelength)
        thisrow, = np.where(fpilines['row'] == row)
        if len(thisrow)==0:
            print('No lines for row ',row)
            nolines[:,row] = True
            continue

        # Global 3-chip fitting
        x = np.zeros([3,len(thisrow)])
        x[0,:] = fpilines['pars'][thisrow,1]
        x[1,:] = chipnum[thisrow]+1
        x[2,:] = 0
        y = fpilines['linewave'][thisrow].data

        ngroup = 1
        npars = npoly+3*ngroup
        pars = np.zeros(npars,float)

        # Get initial guess from arclamp wavelength solution
        pars0 = np.zeros(npoly+3,float)
        #pars0[len(pars0)-7:] = wavecal['a'][3].data[:,row]
        pars0[len(pars0)-7:] = wcoef[:,row]

        # initialize bounds (to no bounds)
        bounds = ( np.zeros(len(pars))-np.inf, np.zeros(len(pars))+np.inf)
        # lock the middle chip position if we have one group, else the central wavelength
        bounds[0][npoly+1] = pars0[npoly+1]-1.e-7
        bounds[1][npoly+1] = pars0[npoly+1]+1.e-7
        
        # use curve_fit to optimize parameters
        try :
            if verbose:
                print('row: ', row, 'nlines: ', len(thisrow))
                print(pars0)
            popt,pcov = curve_fit(wave.func_multi_poly,x,y,p0=pars0,bounds=bounds)
            pars = copy.copy(popt)
            yfit = wave.func_multi_poly(x,*pars)
            res = y-yfit
            rms = np.sqrt(np.mean(res**2))
            if verbose:
                print('res: ',len(thisrow),np.median(res),np.median(np.abs(res)),dln.mad(np.array(res)))
                print(pars)
        except :
            print('Solution failed for row: ', row)
            #import pdb; pdb.set_trace()
            popt = pars*0.
            rms = 999999.

        # Save the parameters
        allpars[:,row] = popt
        allrms[row] = rms


        # Do cubic fit to each chip separately
        #  This produces better results
        chres = np.zeros(len(thisrow),float)
        for ichip,chip in enumerate(chips):
            ind1, = np.where(fpilines['chip'][thisrow]==chip)
            if len(ind1)==0:
                print('No lines detected for this row/chip')
                nolines[ichip,row] = True
                continue
            chind = thisrow[ind1]
            xx = fpilines['pars'][chind,1]
            yy = fpilines['linewave'][chind]
            coef = robust.polyfit(xx,yy,4)  #3
            yfit = robust.npp_polyval(xx,np.flip(coef))
            chres1 = yy-yfit
            chrms = np.sqrt(np.mean(chres1**2))
            chres[ind1] = chres1
            newwcoef[ichip,:,row] = coef
            newwaves[ichip,row,:] = robust.npp_polyval(np.arange(2048),np.flip(coef))
        sig = dln.mad(np.array(chres))
        # this gets rid of the extra wiggle structure in the residuals
        print('chip res: ',len(thisrow),np.median(chres),np.median(np.abs(chres)),sig)
        

        # there is obvious structure in the residuals
        # fitting all lines from just ONE chip at a time gives much lower rms
        # -should I be fitting with local X values and higher order?
        # -should the original arclamp wavelength solutions use a higher order
        #   cubic seems very low
        if doplot:
            xglobal = np.zeros(len(thisrow),float)
            g1,=np.where(x[1,:]==1)
            g2,=np.where(x[1,:]==2)
            g3,=np.where(x[1,:]==3)
            xglobal[g1] = x[0,g1]-1023.5-2048+pars[npoly]
            xglobal[g2] = x[0,g2]-1023.5+pars[npoly+1]
            xglobal[g3] = x[0,g3]-1023.5+2048+pars[npoly+2]

            figfile = 'wave_resid_fiber'+str(row)+'.png'
            matplotlib.use('Agg')
            fig,ax = plt.subplots()
            plt.scatter(xglobal,res)
            plt.scatter(xglobal,chres)
            plt.ylim([-0.02,0.02])
            plt.xlabel('Xglobal (pix)')
            plt.ylabel('Residuals (A)')
            plt.title('Residual to global fit - fiber='+str(row)+' rms='+str(rms)+' npoly='+str(npoly))
            plt.savefig(figfile,bbox_inches='tight')
            print('Saving figure to ',figfile)

    # Arclamp (daily) wavelength solution for each chip/row, used to check and fill in rows
    pix = np.arange(2048).astype(float)
    arcwaves = np.full((3,300,2048),np.nan)
    for ichip,chip in enumerate(chips):
        xx = np.zeros([3,2048])
        xx[0,:] = pix
        xx[1,:] = ichip+1
        xx[2,:] = 0
        for r in range(300):
            if np.all(wcoef[:,r]==0): continue
            w = wave.func_multi_poly(xx,*wcoef[:,r],npoly=npoly)
            if np.all(np.isfinite(w)) and np.min(w)>1.4e4 and np.max(w)<1.8e4:
                arcwaves[ichip,r,:] = w
    arcok = np.all(np.isfinite(arcwaves),axis=2)
    # The arclamp solution varies smoothly across fibers; don't trust one that is >5 A
    #  from the median of its neighbouring fibers (e.g. a failed daily wave fit)
    for ichip in range(3):
        okr, = np.where(arcok[ichip,:])
        bad = []
        for r in okr:
            nbr = okr[(np.abs(okr-r)<=3) & (okr!=r)]
            if len(nbr)<2: continue
            if np.max(np.abs(arcwaves[ichip,r,:]-np.median(arcwaves[ichip,nbr,:],axis=0)))>5.0:
                bad.append(r)
        if len(bad)>0:
            print('Not using arclamp solution for chip '+chips[ichip]+' fibers '+','.join((300-np.array(bad)).astype(str))+' (>5 A from neighbours)')
            arcok[ichip,bad] = False

    # Flag gross fit failures. The (FPI - arclamp) difference is smooth across fibers
    #  (typically <0.5 A from the chip median), so a row that deviates from the median
    #  difference by >5 A anywhere on the chip is a failed fit, e.g. the per-chip
    #  polynomial running away at the chip edges. Failures often come in contiguous
    #  blocks of fibers, so compare to the median over all fibers, not to neighbours.
    badfit = np.zeros((3,300),bool)
    for ichip,chip in enumerate(chips):
        okrows, = np.where(~nolines[ichip,:] & arcok[ichip,:])
        if len(okrows)<10: continue
        delta = newwaves[ichip,okrows,:]-arcwaves[ichip,okrows,:]
        meddelta = np.nanmedian(delta,axis=0)
        for k,row in enumerate(okrows):
            dev = np.abs(delta[k,:]-meddelta)
            if not np.all(np.isfinite(dev)) or np.max(dev)>5.0:
                badfit[ichip,row] = True
                print('Bad FPI solution for chip '+chip+' row '+str(row)+' (fiber '+str(300-row)+'): max deviation %.1f A' % np.nanmax(dev))
        # rows with no usable arclamp solution: just check for out-of-range wavelengths
        for row in np.where(~nolines[ichip,:] & ~arcok[ichip,:])[0]:
            w = newwaves[ichip,row,:]
            if not (np.all(np.isfinite(w)) and np.min(w)>1.4e4 and np.max(w)<1.8e4):
                badfit[ichip,row] = True
    badsol = nolines | badfit

    # Fill in rows/chips with no FPI lines or a bad solution
    #  Use the arclamp solution for that fiber, corrected by the median (FPI - arclamp)
    #  difference of the nearest good fibers on the same chip. If the arclamp solution
    #  for that fiber is not usable either, copy the nearest good fiber.
    for ichip,chip in enumerate(chips):
        badrows, = np.where(badsol[ichip,:])
        if len(badrows)==0: continue
        goodrows, = np.where(~badsol[ichip,:])
        if len(goodrows)==0:
            print('No good FPI rows for chip '+chip+'. Cannot fill in.')
            continue
        goodarc = goodrows[arcok[ichip,goodrows]]
        for brow in badrows:
            if arcok[ichip,brow] and len(goodarc)>0:
                near = goodarc[np.argsort(np.abs(goodarc-brow))][:4]
                deltas = newwaves[ichip,near,:]-arcwaves[ichip,near,:]
                neww = arcwaves[ichip,brow,:] + np.median(deltas,axis=0)
                newwcoef[ichip,:,brow] = robust.polyfit(pix,neww,norder)
                newwaves[ichip,brow,:] = robust.npp_polyval(pix,np.flip(newwcoef[ichip,:,brow]))
                method = 'arclamp + FPI offset of fibers '+','.join((300-near).astype(str))
            else:
                near = goodrows[np.argsort(np.abs(goodrows-brow))][:1]
                newwcoef[ichip,:,brow] = newwcoef[ichip,:,near[0]]
                newwaves[ichip,brow,:] = newwaves[ichip,near[0],:]
                method = 'copied from fiber '+str(300-near[0])
            print('Filled in chip '+chip+' row '+str(brow)+' (fiber '+str(300-brow)+'): '+method)

    #import pdb; pdb.set_trace()

    return newwcoef,newwaves,fpilines
    
def physical_fpiwave(mjd5,observatory,fpilines,fpilinestr,arclinesfile,linewcoef,linewaves,
                     maxdev=3000.0,verbose=True):
    """Replace the line-by-line FPI solution with the physical FPI model where it can be used.

    The line-by-line solution keeps the zero point: one pixel shift, common
    to all fibers and chips, is taken out of the physical solution.  The
    model's own zero point (D from the arcs) moves by 10-45 m/s from night to
    night, and nothing later in the pipeline takes that out (fpishift only
    measures the drift since the FPI exposure), so it would go into the RVs.

    Parameters
    ----------
    mjd5 : int
        Day MJD (selects tonight's arc lines and the era).
    observatory : str
        'apo' or 'lco'.
    fpilines : table
        Measured FPI peaks with line ids (output of fpiwavesol).
    fpilinestr : table
        Unique FPI lines (output of getfpiwave).
    arclinesfile : str
        DailyWave arc line table, apWave-<MJD>_lines.fits.
    linewcoef : numpy.ndarray
        Line-by-line coefficients, (3, 5, 300).
    linewaves : numpy.ndarray
        Line-by-line wavelengths, (3, 300, 2048).
    maxdev : float, optional
        A fiber whose physical solution departs from its line-by-line one by
        more than this (m/s) anywhere keeps the line-by-line one.  Default 3000.

    Returns
    -------
    wcoef, waves : numpy.ndarray
        The merged solution, same shapes as the inputs.
    header : dict
        FITS cards (name -> (value, comment)) describing what was done.
    """
    from . import fpiphys
    header = {'WAVEMETH':('lines','FPI wavelength method (lines/physical)')}
    if not os.path.exists(arclinesfile):
        print('  No arc line table '+arclinesfile+'. Using the line-by-line solution.')
        header['PHYSNOTE'] = ('no arc line table','why the physical model was not used')
        return linewcoef,linewaves,header
    era = fpiphys.select_era(fpiphys.load_eras(observatory),mjd5)
    arcs = fpiphys.read_arclines(arclinesfile,mjd5)
    try:
        out = fpiphys.physical_wavesol(fpilines,fpilinestr,arcs,era,norder=linewcoef.shape[1]-1,
                                       verbose=verbose)
    except Exception as exc:
        print('  Physical FPI model failed ('+str(exc)+'). Using the line-by-line solution.')
        header['PHYSNOTE'] = ('model failed','why the physical model was not used')
        return linewcoef,linewaves,header
    if out is None:
        print('  Too few arc lines or FPI fibers for the physical model. Using the line-by-line solution.')
        header['PHYSNOTE'] = ('too few arc lines or fibers','why the physical model was not used')
        return linewcoef,linewaves,header
    pwcoef,pwaves,ok,info = out
    wcoef = linewcoef.copy()
    waves = linewaves.copy()
    used = []
    ndev = 0
    for r in np.where(ok)[0]:
        dev = 299792458.0*np.abs(pwaves[:,r,:]-linewaves[:,r,:])/linewaves[:,r,:]
        if not np.all(np.isfinite(pwaves[:,r,:])) or np.nanmax(dev)>maxdev:
            ndev += 1
            continue
        used.append(r)
    nused = len(used)
    if nused==0:
        header['PHYSNOTE'] = ('no fiber passed the checks','why the physical model was not used')
        return linewcoef,linewaves,header
    # Keep the line-by-line zero point: remove the common pixel shift
    shift,shift_ms = fpiphys.common_shift(pwaves[:,used,:],linewaves[:,used,:])
    pix = np.arange(waves.shape[2],dtype=float)
    for r in used:
        for ichip in range(3):
            w = pwaves[ichip,r,:]-shift*np.gradient(linewaves[ichip,r,:])
            waves[ichip,r,:] = w
            wcoef[ichip,:,r] = np.polyfit(pix,w,wcoef.shape[1]-1)
    print('  Physical FPI model used for %d fibers (%d kept line-by-line: departure > %.0f m/s)' % (nused,ndev,maxdev))
    print('  Common shift from the line-by-line solution removed: %.4f pixels (%.1f m/s)' % (shift,shift_ms))
    header['WAVEMETH'] = ('physical','FPI wavelength method (lines/physical)')
    header['PHYSERA'] = (info['era'],'physical FPI model era')
    header['PHYSD'] = (info['D'],'FPI cavity size D (Angstrom), set by the arcs')
    header['PHYSEPS'] = (info['eps'],'FPI order offset eps (fixed per era)')
    header['PHYSZERO'] = (shift_ms,'common shift from line-by-line removed (m/s)')
    header['PHYSNFIB'] = (nused,'fibers with the physical solution')
    header['PHYSNARC'] = (info['narc'],'arc lines used to set D')
    header['PHYSARMS'] = (info['arc_rms_ms'],'arc line rms about the model (m/s)')
    header['PHYSFRMS'] = (info['fiber_rms_ms'],'median FPI peak rms per fiber (m/s)')
    return wcoef,waves,header


def save_fpiwave(outfile,mjd5,fpinum,fpiwcoef,fpiwaves,fpilinestr,fpilines,apred='daily',header=None):
    """Write the apWaveFPI files, one per chip, through the datamodel.

    Parameters
    ----------
    outfile : str
        Output name without the chip; the chip is put after "WaveFPI".
    mjd5 : int
        Day MJD.
    fpinum : int
        FPI full-frame exposure number (FRAME card).
    fpiwcoef : numpy.ndarray
        Wavelength coefficients, (3, 5, 300).
    fpiwaves : numpy.ndarray
        Wavelengths, (3, 300, 2048).
    fpilinestr : table
        Unique FPI lines and their wavelengths (with a ``chip`` column).
    fpilines : table
        Every FPI line measured in the full frame (with a ``chip`` column).
    apred : str, optional
        Reduction version (APRED card).  Default "daily".
    header : dict, optional
        Extra primary-header cards, name -> (value, comment), e.g. WAVEMETH.

    Returns
    -------
    None
    """

    nchips,npoly,nfibers = fpiwcoef.shape
    if os.path.dirname(outfile)!='':
        os.makedirs(os.path.dirname(outfile),exist_ok=True)

    # Save the new wavelength solution
    for ichip,chip in enumerate(chips):
        hdu = fits.HDUList()
        hdu.append(fits.PrimaryHDU())
        hdu[0].header['FRAME'] = fpinum
        hdu[0].header['NPOLY'] = npoly
        hdu[0].header['COMMENT'] = 'HDU#1 : wavelength calibration parameters [5,300]'
        hdu[0].header['COMMENT'] = 'HDU#2 : wavelength calibration array [300,2048]'
        hdu[0].header['COMMENT'] = 'HDU#3 : table of unique FPI lines and wavelengths'
        hdu[0].header['COMMENT'] = 'HDU#4 : table of full-frame FPI line measurements'
        hdu[0].header['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
        hdu[0].header['APRED'] = (apred, 'APOGEE reduction version')
        if header is not None:
            for k,v in header.items():
                hdu[0].header[k] = v
        hdu.append(fits.ImageHDU(fpiwcoef[ichip,:,:]))
        hdu[1].header['COMMENT'] = 'Wavelength calibration parameters [5,300]'
        hdu[1].header['EXTNAME'] = 'WAVEPARS'
        hdu.append(fits.ImageHDU(fpiwaves[ichip,:,:]))
        hdu[2].header['COMMENT'] = 'Wavelength calibration array [300,2048]'
        hdu[2].header['EXTNAME'] = 'WAVELENGTH'
        ind, = np.where(fpilinestr['chip']==chip)
        hdu.append(fits.table_to_hdu(Table(fpilinestr[ind])))
        hdu[3].header['COMMENT'] = 'Table of unique FPI lines and wavelengths'
        hdu[3].header['EXTNAME'] = 'FPIWAVE'
        ind, = np.where(fpilines['chip']==chip)
        hdu.append(fits.table_to_hdu(Table(fpilines[ind])))
        hdu[4].header['COMMENT'] = 'Table of full-frame FPI line measurements'
        hdu[4].header['EXTNAME'] = 'FPILINES'
        from .. import datamodel as dm
        values = dict(wcoef=fpiwcoef[ichip,:,:], wavelength=fpiwaves[ichip,:,:],
                      fpiwave=Table(fpilinestr[np.where(fpilinestr['chip']==chip)[0]]),
                      fpilines=Table(fpilines[ind]))
        dm.write_files(dm.from_hdus("WaveFPI", hdu, values), "WaveFPI",
                       outfile.replace('WaveFPI','WaveFPI-'+chip))

        
def load_fpi_wave(fpiid,load,vers=None,instrument=None):
    """ Read the apWaveFPI solution of fpiid (for its MJD).

    Returns
    -------
    dict
       file : str
          The apWaveFPI file name (chip-independent).
       waveframe : dict
          The three chip HDULists.
       npoly, norder : int
       waves : ndarray (3, 300, 2048)
          Wavelengths of each chip.
    """
    if vers is None : vers = load.apred
    if instrument is None : instrument = load.instrument
    reduxdir = os.environ['APOGEE_REDUX']+'/'+vers+'/'
    mjd = int(load.cmjd(fpiid))
    print('loading fpiid wavelength solution: ', fpiid)
    fpiwavefile = reduxdir+'cal/'+instrument+'/wave/'+load.prefix+'WaveFPI-%5d-%8d.fits' % (mjd,fpiid)
    waveframe = load._readchip(fpiwavefile,load.prefix+'WaveFPI')
    npoly = waveframe['a'][0].header['NPOLY']
    norder = npoly-1
    waves = np.zeros((3,300,2048),float)
    for ichip,chip in enumerate(chips):
        waves[ichip,:,:] = waveframe[chip][2].data
    return {'file':fpiwavefile, 'waveframe':waveframe, 'npoly':npoly,
            'norder':norder, 'waves':waves}


def fpishift(frame,fpiwave,telescope='apo25m',verbose=False):
    """ Wavelengths of one exposure from its FPI lines.

    For each chip the FPI lines of the two FPI fibers (75 and 225, or 87
    and 218 at lco25m) are matched to those of the apWaveFPI reference
    (within 1.5 pixels), a linear surface is fitted to the X shifts
    (fpisurfit, method 'xy'), and each fiber's reference wavelengths are
    refitted at the shifted positions.  Fibers with bad wavelengths take
    a neighbour's.

    Parameters
    ----------
    frame : dict
       The three chip HDULists of the ap1D, as ApLoad.ap1D gives them.
    fpiwave : dict
       The reference solution (load_fpi_wave).
    telescope : str
    verbose : bool

    Returns
    -------
    dict
       waves : ndarray (3, 300, 2048)
       chippars : ndarray (3, 14, 300)
          Wavelength coefficients in the WAVEPARS form.
       coef : ndarray (3, norder+1, 300)
       lincoef : ndarray (3, 4)
          The surface fit of each chip.
       lincoefs : list
          The same, as fpisurfit returned them (for the header cards).
       linestr : list of Table
          FPI lines found on each chip.
       mlinestr : list
          Matched lines of each chip, with dx.
       method : str
          The surface-fit method.
    """
    waveframe = fpiwave['waveframe']
    npoly = fpiwave['npoly']
    norder = fpiwave['norder']
    waves = fpiwave['waves']

    # FPI fibers
    fpirows = [75,225]
    if telescope == 'lco25m': fpirows = [87,218]

    newwaves = np.zeros((3,300,2048),float)
    newcoef = np.zeros((3,norder+1,300),float)    
    newchippars = np.zeros([3,14,300],float)
    newlincoef = np.zeros([3,4],float)
    alllinestr = []
    allmlinestr = []
    alllincoef = []

    # Do each chip separately
    for ichip,chip in enumerate(chips):
        print('chip: ',chip)

        # Find the FPI lines
        linestr = fitlines(frame,fpirows,chips=[chip],verbose=verbose)
        linestr['x'] = linestr['pars'][:,1]
        
        # Match up the lines with the reference frame
        fpilinestr = Table(waveframe[chip][3].data)   # unique FPI lines
        fpilines = Table(waveframe[chip][4].data)     # all lines, these already have lineid's and linewave 
        fpilines['x'] = fpilines['pars'][:,1]
        mlinestr = []     # matched lines
        mfpilines = []    # matched lines
        for f in fpirows:
            indfpi, = np.where(fpilines['row']==f)
            indline, = np.where(linestr['row']==f)
            if len(indfpi)>0 and len(indline)>0:
                fpilines1 = fpilines[indfpi]
                linestr1 = linestr[indline]
                # crossmatch the two lists of positions, find matches within 1 pixel
                x1 = np.vstack((np.array(linestr1['pars'][:,1]),np.zeros(len(linestr1),float))).T
                x2 = np.vstack((np.array(fpilines1['pars'][:,1]),np.zeros(len(fpilines1),float))).T
                dist,ind = coords.crossmatch(x1,x2,max_distance=5.0)
                gd, = np.where(dist<1.5)
                print('row: ',f,' ',len(gd),' matches within 1.5 pixels')
                ind1 = gd
                ind2 = ind[gd]
                if len(mlinestr)==0:
                    mlinestr = linestr1[ind1]
                    mfpilines = fpilines1[ind2]
                else:
                    mlinestr = np.append(mlinestr,linestr1[ind1])
                    mfpilines = np.append(mfpilines,fpilines1[ind2])
            else:
                print('row: ',f,' No measured FPI lines')
        mlinestr = dln.addcatcols(mlinestr,np.dtype([('dx',float)]))
        mlinestr['dx'] = mlinestr['x']-mfpilines['x']

        # Perform the linear surface fit
        fpifitmethod = 'xy'
        lincoef,xoffset = fpisurfit(mlinestr,mfpilines,method=fpifitmethod)
        print('Xshift 2D fit coef: ',lincoef)
        newlincoef[ichip,:] = lincoef
    
        # Get new wavelength solutions for each fiber using the
        #  shifts in X position
        # loop over rows
        # [14,300]
        #oldpars = frame[chip][5].data
        x = np.arange(2048)
        chipoffsets = [-143.8, 0.0, 154.4]  # mean chip offsets
        for irow in np.arange(300):
            # get wavelengths for the FPI reference frame
            w1 = waves[ichip][irow,:]
            x1 = x+xoffset[irow,:]  # new x positions
            # refit polynomial
            newcoef1 = robust.polyfit(x1,w1,norder)
            newwave1 = robust.npp_polyval(x,np.flip(newcoef1))
            newcoef[ichip,:,irow] = newcoef1
            newwaves[ichip,irow,:] = newwave1
            # 14 parameter chip coefficients
            pw = npoly-1-np.arange(npoly)
            #xoffset1 = oldpars[0,irow]
            xoffset1 = -1023.5 + (ichip-1)*2048 + chipoffsets[ichip]
            polypars = np.polyfit((x+xoffset1)/3000.,newwave1,norder)  # refit for (x+xoffset)/3000 values
            newchippars[ichip,:,irow] = np.append([xoffset1, 0., 0., 1., 0., 0.], 
                                                  np.flip( np.append(np.zeros(8-npoly),polypars)))

        # Fix wavelengths for broken fibers
        #  just use neighboring good fibers
        #  bad = all zeros, or non-finite/out-of-range values (e.g. 999999 fill values
        #  in FPI reference solutions made before the fpiwavesol fill-in fix)
        totwave = np.sum(newwaves[ichip,:,:],axis=1)
        rowok = np.all(np.isfinite(newwaves[ichip,:,:]) & (newwaves[ichip,:,:] > 1.4e4) &
                       (newwaves[ichip,:,:] < 1.8e4),axis=1)
        goodwave = (totwave > 1) & rowok
        bdrows, = np.where(~goodwave)
        for brow in bdrows:
            if brow==0:
                newcoef[ichip,:,brow] = newcoef[ichip,:,brow+1]
                newwaves[ichip,brow,:] = newwaves[ichip,brow+1,:]
            elif brow==299:
                newcoef[ichip,:,brow] = newcoef[ichip,:,brow-1]
                newwaves[ichip,brow,:] = newwaves[ichip,brow-1,:]
            else:
                if goodwave[brow+1]:
                    newcoef[ichip,:,brow] = newcoef[ichip,:,brow+1]
                    newwaves[ichip,brow,:] = newwaves[ichip,brow+1,:]
                else:
                    newcoef[ichip,:,brow] = newcoef[ichip,:,brow-1]
                    newwaves[ichip,brow,:] = newwaves[ichip,brow-1,:]
        alllinestr.append(linestr)
        allmlinestr.append(mlinestr)
        alllincoef.append(lincoef)

    return {'waves':newwaves, 'chippars':newchippars, 'coef':newcoef,
            'lincoef':newlincoef, 'lincoefs':alllincoef,
            'linestr':alllinestr, 'mlinestr':allmlinestr,
            'method':fpifitmethod}


def fpi1dwavecal(planfile=None,frameid=None,out=None,instrument=None,fpiid=None,
                 vers='daily',telescope='apo25m',plugmap=None,verbose=False):
    """ 
    Determine positions of FPI lines and figure out shifts for all fibers
    """

    # Deal with the two cases: 1) planfile, or 2) individual exposure
    if planfile is not None:
        # read planfile
        if type(planfile) is dict:
            p = planfile
            dirname = '.'
        else :
            p = plan.load(planfile,np=True)
            dirname = os.path.dirname(planfile)
        telescope = p['telescope']
        instrument = p['instrument']
        vers = p['apred_vers']
    # single exposure, make fake plan file dictionary
    else:
        p={}
        p['APEXP']={}
        p['APEXP']['name']=[str(frameid)]
        p['mjd'] = int(frameid) // 10000  + 55562
        p['waveid'] = str(fpiid)
        p['fpiid'] = str(fpiid)        
        if plugmap is None :
            p['platetype'] = 'sky'
        else :
            p['platetype'] = 'object'
            p['plugmap'] = plugmap
        p['telescope'] = telescope
        if telescope == 'lco25m' : instrument = 'apogee-s'
        else : instrument = 'apogee-n'
        p['apred_vers'] = vers
        p['instrument'] = instrument

    
    reduxdir = os.environ['APOGEE_REDUX']+'/'+vers+'/'
    observatory = {'apo25m':'apo', 'apo1m':'apo', 'lco25m':'lco'}[telescope]
    datadir = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
    load = apload.ApLoad(apred=vers,instrument=instrument,telescope=telescope)
    # Load the wavelength array/solution
    fpiwave = load_fpi_wave(fpiid,load,vers=vers,instrument=instrument)
    fpiwavefile = fpiwave['file']

    # Loop over all frames in the planfile and assess FPI lines in each
    grid = []
    ytit = []
    x = np.arange(2048).astype(float)
    for iframe,name in enumerate(p['APEXP']['name']) :
        name = str(name)  # make sure it's a string
        print('frame: ', name)
        frame = load.ap1D(int(name))

        res = fpishift(frame,fpiwave,telescope=telescope,verbose=verbose)
        newwaves, newchippars = res['waves'], res['chippars']
        # As before, every chip's FPITABLE gets the lines of the last chip (c)
        linestr = res['linestr'][-1]
        mlinestr, newlincoef = res['mlinestr'], res['lincoef']

        for ichip,chip in enumerate(chips):
            # Update header for this chip
            lincoef = res['lincoefs'][ichip]
            frame[chip][0].header['HISTORY'] = 'Added wavelengths from FPI cal, fpiid: '+str(fpiid)
            frame[chip][0].header['FPIMETHD'] = res['method']
            frame[chip][0].header['FPINPARS'] = len(lincoef)
            for ip,par in enumerate(lincoef):
                frame[chip][0].header['FPIPAR'+str(ip)] = par
            frame[chip][0].header['FPIFILE'] = fpiwavefile
            frame[chip][0].header['WAVEFILE'] = fpiwavefile
            frame[chip][0].header['WAVEHDU'] = 5

        # Rewrite out 1D file with adjusted wavelength information
        outname = load.filename('1D',num=int(name),mjd=load.cmjd(int(name)))
        print('Writing to ',outname)
        for ichip,chip in enumerate(chips) :
            hdu = fits.HDUList()
            hdu.append(frame[chip][0])           # header
            hdu[0].header['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
            hdu[0].header['APRED'] = (load.apred, 'APOGEE reduction version')
            hdu.append(frame[chip][1])           # flux
            hdu[1].header['EXTNAME'] = 'FLUX'
            hdu.append(frame[chip][2])           # err
            hdu[2].header['EXTNAME'] = 'ERROR'
            hdu.append(frame[chip][3])           # mask
            hdu[3].header['EXTNAME'] = 'MASK'
            hdu.append(fits.ImageHDU(newwaves[ichip,:,:]))      # wavelength array
            hdu[4].header['EXTNAME'] = 'WAVELENGTH'
            hdu.append(fits.ImageHDU(newchippars[ichip,:,:]))   # wave coefficients
            hdu[5].header['EXTNAME'] = 'WAVEPARS'
            hdu.append(fits.table_to_hdu(linestr))              # FPI 2-fiber lines table
            hdu[6].header['EXTNAME'] = 'FPITABLE'
            if os.path.dirname(outname)!='':
                os.makedirs(os.path.dirname(outname),exist_ok=True)
            hdu.writeto(outname.replace('1D-','1D-'+chip+'-'),overwrite=True)
            hdu.close()
            
        # Plots
        plot = None
        if plot is not None:
            plot = dirname+'/plots/fpipixshift-'+name+'-'+str(fpiid)
            try: os.mkdir(dirname+'/plots')
            except: pass

            # this is the plotting code from wave.skycal()
            # needs to be updated

            import pdb; pdb.set_trace()
            
            # plot the pixel shift for each chip derived from the FPI lines
            fig,ax = plots.multi(1,1)
            wfig,wax = plots.multi(1,3)
            for ichip,chip in enumerate(chips):
                gd = np.where(mlinestr['chip'] == chip)[0]
                med = np.median(mlinestr['dx'][gd])
                x = mlinestr['x'][gd]
                y = mlinestr['row'][gd]
                z = mlinestr['dx'][gd]
                zfit = func_poly2d(x,y,*newlincoef[ichip,:])
                plots.plotp(ax,x,y,color=colors[ichip],xr=[0,2048],yr=[med-0.2,med+0.2],
                            size=12,xt='X',yt='Pixel shift')
                plots.plotc(wax[ichip],x,y,z,zr=[-1,1],yr=[med-0.5,med+0.5],
                            xr=xlim[ichip],size=12,xt='Wavelength',yt='Pixel shift')
                gdfit = np.where(np.abs(y-med) < 0.5)[0]
                xx = np.arange(300)
                yy = w[0]*xx
                yy += w[ichip+1]
                plots.plotl(ax,xx,yy,color=colors[ichip])
                if waveid > 0 : label = 'Frame: {:s}  Waveid: {:8d}'.format(name,waveid)
                else : label = 'Frame: {:s}  Delta from ap1dwavecal'.format(name)
                ax.text(0.1,0.9,label,transform=ax.transAxes)
            if type(plot) is str or type(plot) is unicode: 
                wfig.tight_layout()
                wfig.savefig(plot+'_wave.png')
                fig.savefig(plot+'.png')
                grid.append(['../plots/'+os.path.basename(plot)+'.png','../plots/'+os.path.basename(plot)+'_wave.png'])
                ytit.append(name)
            else: 
                plt.show()
                plt.draw()
                pdb.set_trace()
            plt.close('all')

    
def fpisurfit(mlinestr,mfpilines,method='y'):
    """
    Fit linear surface to FPI line offsets
    mlinestr: (matched) measured lines in this exposure
    mfpilines: (matched)  measured lines from the full-frame FPI reference exposure
    method: "y" means only a surface in Y, while "xy" means linear surface
            in X and Y (row/fiber).
    """

    # Get unique rows
    rows = np.unique(mlinestr['row'])
    nrows = len(rows)
    npix = 2048
    x = np.arange(npix).astype(float)

    # Linear surface in X
    if method=='y':

        # translated from fpi_peaks_ylinsurf.pro

        # median dx values for reference fibers
        refmeddx = np.zeros(len(rows),float)        
        for irow,row in enumerate(rows):
            indline, = np.where(mlinestr['row']==row)
            indfpi, = np.where(mfpilines['row']==row)
            mlinestr1 = mlinestr[indline]
            mfpilines1 = mfpilines[indfpi]
            refmeddx[irow] = np.median(mlinestr1['x']-mfpilines1['x'])
        # linear fit of dx in Y
        pars = np.poly_fit(rows,refmeddx,1)
        yyall = (np.arange(300).reshape(300,1)+np.zeros(npix,float)).T
        dxoffset = np.polyval(pars,yyall)
        dxoffset = dxoffset.reshape(npix,300).T  # [300,2048]

        return pars, dxoffset

    # Linear surface in X and Y
    elif method=='xy':

        # translated from fpi_peaks_xylinsurf.pro

        ncoef = 4   # 3 or 4 for linear surface, need 4 to get a good fit
        # Loop over the rows and get robust linear fits
        refcoef = np.zeros((2,len(rows)),float)
        xx = np.zeros(nrows*npix,float)
        yy = np.zeros(nrows*npix,float)
        zz = np.zeros(nrows*npix,float)
        for irow,row in enumerate(rows):
            indline, = np.where(mlinestr['row']==row)
            indfpi, = np.where(mfpilines['row']==row)
            mlinestr1 = mlinestr[indline]
            mfpilines1 = mfpilines[indfpi]
            coef1 = robust.polyfit(mlinestr1['x'],mlinestr1['x']-mfpilines1['x'],1)
            refcoef[:,irow] = coef1
            xx[irow*npix:(irow+1)*npix] = x
            yy[irow*npix:(irow+1)*npix] = row
            zz[irow*npix:(irow+1)*npix] = robust.npp_polyval(x,np.flip(coef1))

        # Now perform linear surface fit
        err = zz*0+1
        initpar = np.zeros(ncoef,float)
        xinp = np.zeros((nrows*npix,2),float)
        xinp[:,0] = xx
        xinp[:,1] = yy
        pars,pcov = curve_fit(func_poly2d_wrap,xinp,zz,p0=initpar,sigma=err)
        dx_fit = func_poly2d_wrap(xinp,*pars)
        perror = np.diag(np.sqrt(pcov))
        xxall = x.reshape(npix,1)+np.zeros(300,float)
        yyall = (np.arange(300).reshape(300,1)+np.zeros(npix,float)).T
        dxoffset = func_poly2d(xxall.flatten(),yyall.flatten(),*pars)
        dxoffset = dxoffset.reshape(npix,300).T  # [300,2048]
        mnx = np.median(mlinestr['x'])

        # Compare 2D fit to original line offsets
        dx_lines = mlinestr['x']-mfpilines['x']
        dx_lines_fit = func_poly2d(mlinestr['x'],mlinestr['row'],*pars)
        sig = dln.mad(dx_lines-dx_lines_fit,zero=True)
        gdlines, = np.where(np.abs(dx_lines-dx_lines_fit) < 4*sig)
        rms = np.sqrt(np.mean((dx_lines[gdlines]-dx_lines_fit[gdlines])**2))
        print('rms = %.4f pixels' % rms)
        print('sig = %.4f pixels' % sig)

        return pars, dxoffset

    else:
        raise Exception('method '+str(method)+' not supported')

    return lincoef, xoffset

def func_poly2d_wrap(x,*args):
    """ thin wrapper for curve_fit"""
    xx = x[:,0]
    yy = x[:,1]
    return func_poly2d(xx,yy,*args)

def func_poly2d(x,y,*args):
    """ 2D polynomial surface"""

    p = args
    np = len(p)
    if np==0:
        a = p[0] 
    elif np==3:
        a = p[0] + p[1]*x + p[2]*y 
    elif np==4:
        a = p[0] + p[1]*x + p[2]*x*y + p[3]*y 
    elif np==6:
        a = p[0] + p[1]*x + p[2]*x**2 + p[3]*x*y + p[4]*y + p[5]*y**2
    elif np==8:
        a = p[0] + p[1]*x + p[2]*x**2 + p[3]*x*y + p[4]*(x**2)*y + p[5]*x*y**2 + p[6]*y + p[7]*y**2
    elif np==11:
        a = p[0] + p[1]*x + p[2]*x**2.0 + p[3]*x**3.0 + p[4]*x*y + p[5]*(x**2.0)*y + \
            p[6]*x*y**2.0 + p[7]*(x**2.0)*(y**2.0) + p[8]*y + p[9]*y**2.0 + p[10]*y**3.0
    elif np==15:
        a = p[0] + p[1]*x + p[2]*x**2 + p[3]*x**3 + p[4]*x**4 + p[5]*y + p[6]*x*y + \
            p[7]*(x**2)*y + p[8]*(x**3)*y + p[9]*y**2 + p[10]*x*y**2 + p[11]*(x**2)*y**2 + \
            p[12]*y**3 + p[13]*x*y**3 + p[14]*y**4
    elif np==21:
        a = p[0] + p[1]*x + p[2]*x**2 + p[3]*x**3 + p[4]*x**4 + p[5]*x**5 + p[6]*y + p[7]*x*y + \
            p[8]*(x**2)*y + p[9]*(x**3)*y + p[10]*(x**4)*y + p[11]*y**2 + p[12]*x*y**2 + \
            p[13]*(x**2)*y**2 + p[14]*(x**3)*y**2 + p[15]*y**3 + p[16]*x*y**3 + p[17]*(x**2)*y**3 + \
            p[18]*y**4 + p[19]*x*y**4 + p[20]*y**5
    else:
        raise Exception('Only 3, 4, 6, 8, 11 amd 15 parameters supported')

    return a

    
def frame2mjd(frame) :
    """ Get MJD from frame number """
    mjd = 55562+int(frame//10000)
    return mjd

def mjd2day(mjd) :
    """ Get frame day number from MJD """
    daynum = int(mjd)-55562
    return daynum
