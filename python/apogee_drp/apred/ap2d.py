#!/usr/bin/env python
"""APOGEE 2D-to-1D extraction (port of IDL AP2D/AP2DPROC).

Extracts the fiber spectra of ap2D images with the empirical or model PSF.
Extracted PSFs are cached between frames of the same calibration.

- ap2dproc: the extraction kernel.  With outtype='1X' it writes the
  uncalibrated extraction (ap1X); with '1D' (the old default) it can also
  divide by the apFlux and add wavelengths, and writes the ap1D.
- extract: the 2d step for one exposure (ap2D -> ap1X), from its recipe.
- ap2d: the plan-file entry point (bin/ap2d --planfile, bin/apred).  It is
  now a shim: for each frame of the plan it runs extract and then
  calib1d.run (ap1X -> ap1D, apred/calib1d.py), with the plan's
  calibrations and its FPI-or-sky choice.

See docs/design/ap2d-stage.md.
"""


import os
import sys
import time
import numpy as np
from .. import datamodel as dm
from ..datamodel.frame import ChipFrame
from ..utils import plan,apload,platedata,utils,lock,bitmask
from . import psf,wave
from dlnpyutils import utils as dln
from astropy.io import fits
import subprocess
import getpass

global savedepsf, savedepsffiles, epsfchip 
try:
    dum = len(savedepsfiles)
except: # initialize if needed
    savedepsffiles = [None,None,None]  # initialize if needed 
    epsfchip = [None,None,None]

BADERR = 1.0000000e+10
pixelmask = bitmask.PixelBitMask()
PIXBADVAL = pixelmask.badval()

def write_atomic(data, kind, outfile):
    """ Write one datamodel file under a temporary name in the same
    directory, then move it into place (os.replace), so a crash never
    leaves a half-written file.  Compressed when outfile ends in .fz."""
    outdir = os.path.dirname(outfile) or '.'
    os.makedirs(outdir,exist_ok=True)
    tmpfile = os.path.join(outdir,'.tmp-'+str(os.getpid())+'-'+os.path.basename(outfile))
    try:
        dm.write_files(data, kind, tmpfile, compress=outfile.endswith('.fz'))
        os.replace(tmpfile,outfile)
    finally:
        if os.path.exists(tmpfile): os.remove(tmpfile)
    return outfile

def errout(data):
    """ Errout sets the value to output for the error for bad pixels """
    bad = ((data==BADERR) | (data <= 0) | (np.isfinite(data)==False))
    if np.sum(bad)>0:
        data[bad] = BADERR
    return data
    
def ap2dproc(inpfile,psffile,extract_type=1,apred=None,telescope=None,load=None,
             modelpsffile=None,outdir=None,clobber=False,fixbadpix=False,
             fluxcalfile=None,responsefile=None,wavefile=None,skywave=False,
             plugmap=0,highrej=7,lowrej=10,recenterfit=False,recenterln2=False,fitsigma=False,
             refpixzero=False,outlong=False,nowrite=False,npolyback=0,
             chips=[0,1,2],fibers=None,compress=False,verbose=False,
             silent=False,unlock=False,outtype='1D',header_cards=None):
    """
    This program extracts a 2D APOGEE image.
    This is called from AP2D

    Parameters
    ----------
    inpfile : str
        The name of the 2D APOGEE file.  This
          should be the directory and the ID8
          concatenated.
    psffile : str
        The name of the calibration PSF file to
          use. This should also be the directory
          and "base" name or ID concatenated.
    extract_type : int, optional
        The extraction method to use:
          1-Boxcar extraction (the default)
          2-PSF image extraction
          3-Gaussian PSF fitting extraction
          4-Jon's Empirical PSF extraction
          5-Model PSF extraction
    apred : str, optional
        The APOGEE reduction version, e.g. 'daily'.
    telescope : str, optional
        The telescope, e.g. 'apo25m', 'lco25m'.
    load : ApLoad
        The ApLoad object.  Either this must be input or
          apred and telescope
    modelpsffile : str
        The name of the Model PSF calibration file to
          use. This should also be the directory
          and "base" name or ID concatenated.
    outdir : str, optional
        The output directory.  By default the 1D extracted
          files are written to the same directory that
          the input 2D files are in.
    fluxcalfile : str, optional
        The name of the relative flux calibration file to use.
          This should also be the directory and "base" name
          or ID concatenated.
    wavefile : str, optonal
        The name of the wavelength calibration to use to
          add wavelengths to the output file.  This should
          also be the directory and "base" name or ID concatenated.
    skywave : boolean,, optional
          To enable a pixel-shift to wavelength solution based on sky lines
    plugmap : str, optional
          To specify a plugmap for the sky-line wavelength solution.
            if plugmap is given, only use SKY fibers for the correction.
    highrej : int, optional
        High rejection threshold for Gaussian PSF fitting
          The default is 7.
    lowrej : int, optional
        Low rejection threshold for Gaussian PSF fitting
          The default is 10.
    npolyback: int, optional
        The number of polynomial coeffiecients to use for
          the background.  Only for extract_type=3 for now.
          The default is npolyback=0.
    recenterfit : boolean, optional
           Recenter the traces/PSF with one constant offset for
            each chip.  The shift is found empirically from
            the image itself.  Default is False.
    recenterln2 : boolean, optional
           Recenter the traces/PSF with one constant offset for
             all chip.  The shift is determined by the LN2LEVEL
             header value in the image compared to the PSF file
             and an empirically derived relation between the
             LN2LEVEL and fiber trace shifts.  The LN2 level
             (due to gravity) slightly warps the instrument and
             shifts the traces (by fractions of a pixel).
             Default is False.
    refpixzero : boolean, optional
           Set the image zeropoint using the reference pixels.
             Default is False.
    fibers : list, optional
        Array of fibers to extract (0 for first fiber).  Default
          is all fibers.
    chips : list, optional
        Array of chips to use (0 for first chip).  Default is [0,1,2].
    fitsigma : boolean, optional
        Allow the sigma to vary for extract_type=3.  Default is False.
    fixbadpix : boolean, optional
        Fix bad pixels using 2D interpolation of neighboring
            pixels.  Default is False.
    outlong : boolean, optional
        The output files should use LONG type intead of FLOAT.
          This actually takes up the same amount of space, but
          this can be losslessly compressed with FPACK.  Default is False.
    nowrite : boolean, optional
        Don't write the output to files.  Default is False.
    clobber : boolean, optional
        Overwrite existing files.  Default is False.
    verbose : boolean, optional
        Print a lot of information to the screen.  Default is False.
    silent : boolean, optional
        Don't print anything to the screen. Default is False.
    unlock : boolean, optional
        Delete lock file and start fresh.  Default is False.
    outtype : str, optional
        '1D' (default): write ap1D files, as ap2d() always has.
        '1X': write the uncalibrated extraction (ap1X, the 2d step); then
          fluxcalfile, responsefile and wavefile must be None, and each
          chip's file gets that chip's own header (ap1D files get the
          last chip's header, as before).
    header_cards : dict, optional
        Cards added to the primary header of each output file, as
        {keyword: value or (value, comment)}.
    
    Returns
    -------
    1D extracted spectra are output.  One file for each frame.
    output : table
        Structure with the extracted spectra for all three chips.
    outmodel : table
        Structure with the model of the 2D image for all three chips.

    Example
    -------
    output,outmodel = ap2dproc(inpfile,tracefile,outdir,1)

    Written by D.Nidever  July 2010
    Translated to python by D.Nidever  Feb 2022  
    """
     
    # Output type: ap1D (calibrated as requested) or ap1X (extraction only)
    if outtype not in ('1D','1X'):
        raise ValueError("outtype must be '1D' or '1X'")
    if outtype=='1X' and (fluxcalfile is not None or responsefile is not None
                          or wavefile is not None):
        raise ValueError('ap1X files are not flux-calibrated and have no wavelengths')

    # Output directory
    if outdir is None:
        outdir = os.path.dirname(inpfile)+'/' 
    if outdir.endswith('/')==False:
        outdir += '/'
     
    chiptag = ['a','b','c'] 

    # Need load or apred+telescope
    if apred is None and telescope is None and load is None:
        raise ValueError(' Must input load or apred+telescope')
    if load is None:
        load = apload.ApLoad(apred=apred,telescope=telescope)

    localdir = os.environ['APOGEE_LOCALDIR']
    localdir += '/'+load.apred
    if os.path.exists(localdir)==False: os.makedirs(localdir,exist_ok=True)
        
    # outdir must be a string outdir must be a string 
    #if size(outdir,/type) != 7:if size(outdir,/type) != 7: 
    #  print('outdir must be a string'  print('outdir must be a string' 
    #  return  return 

    # Does the output directory exist?
    if os.path.exists(outdir)==False: 
        if not silent:
            print('')
            print('creating ',outdir)
        os.makedirs(outdir,exist_ok=True)
     
    # Chips to extract
    if len(chips) > 3 or np.min(chips)<0 or np.max(chips)>2: 
        raise ValueError( 'chips must have <=3 elements with values [0-2].')
     
    # Fibers to extract
    if fibers is not None:
        if len(fibers) > 300 or np.min(fibers) < 0 or np.max(fibers) > 299 : 
            raise ValueError('fibers must have <=300 elements with values [0-299].')
     
    # make the filenames and check the files

    fdir = os.path.dirname(inpfile) 
    base = os.path.basename(inpfile) 
    if os.path.exists(fdir)==False:
        print('directory '+fdir+' not found')
        return [],[]
     
    baseframeid = '%08d' % int(base)
    files = [fdir+'/'+load.prefix+'2D-'+ch+'-'+baseframeid+'.fits' for ch in chiptag]
    exists = [os.path.exists(f) for f in files]
    framenum = int(base)
    #info = apfileinfo(files)
    #okay = (info.exists and info.sp2dfmt and info.allchips and ((info.naxis == 3) or (info.exten == 1))) 
    okay = np.sum(exists) == 3
    if not okay:
        if not silent: 
            print('halt: there is a problem with files: '+' '.join(files))
        #import pdb; pdb.set_trace() 
        return [],[]
         
    # Get PSF info
    psf_dir = os.path.dirname(psffile) 
    psf_base = os.path.basename(psffile) 
    if os.path.exists(psf_dir) == False: 
        if not silent: 
            print('halt: psf directory '+psf_dir+' not found')
        #import pdb; pdb.set_trace() 
        return [],[]
     
    psfframeid = '%08d' % int(psf_base)
    psffiles = list(load.filename('PSF', num=psfframeid, chip=chiptag).values())
    epsffiles = list(load.filename('EPSF',num=psfframeid, chip=chiptag).values())
    if not load.product_exists('psf', int(psfframeid)):
        if not silent: 
            print('halt: there is a problem with psf files: '+' '.join(psffiles))
        #import pdb; pdb.set_trace() 
        return [],[]
     
    if not silent: 
        print('')
        print('Extracting file ',inpfile)
        print('--------------------------------------------------')
     

    # Parameters
    frame = load.ap2D(int(base))
    mjd5 = int(load.cmjd(int(base)))
    nreads = frame['a'][0].header['nread']
    if not silent: 
        print('mjd5 = ',str(mjd5))
         
    # Check header
    head = fits.getheader(files[0],0)
         
    # determine file type determine file type 
    #-------------------------------------------- 
    # dark - should be processed with  dark - should be processed with 
    # flat flat 
    # lamps lamps 
    # object frame object frame 
    #obstype = sxpar(head,'obstype',count=nobs)obstype = sxpar(head,'obstype',count=nobs) 
    imagetyp = head.get('imagetyp')
    if imagetyp is None:
        if not silent: 
            print('no imagetyp keyword found for '+baseframeid)
     
    #obstype = strlowcase(str(obstype,2))obstype = strlowcase(str(obstype,2)) 
    imagetyp = str(imagetyp).lower()
     
    # Double-check the flux calibration file
    if fluxcalfile is not None: 
        fluxcalfiles = [os.path.join(os.path.dirname(fluxcalfile),load.prefix+'Flux-'+ch+'-'+os.path.basename(fluxcalfile)+'.fits') for ch in chiptag]
        ftest = [os.path.exists(f) for f in fluxcalfiles]
        if np.sum(ftest) < 3: 
            if not silent: 
                print('halt: problems with flux calibration file '+fluxcalfile)
            #import pdb; pdb.set_trace() 
            return [],[]
         
    # Double-check the response calibration file
    if responsefile is not None: 
        responsefiles = [os.path.join(os.path.dirname(responsefile),load.prefix+'Response-'+ch+'-'+os.path.basename(responsefile)+'.fits') for ch in chiptag]
        ftest = [os.path.exists(f) for f in responsefiles]
        if np.sum(ftest) < 3: 
            if not silent: 
                print('halt: problems with response calibration file '+responsefile)
            #import pdb; pdb.set_trace() 
            return [],[]
         
    # Double-check the wave calibration file
    if wavefile is not None: 
        wavefiles = [os.path.join(os.path.dirname(wavefile),load.prefix+'Wave-'+ch+'-'+os.path.basename(wavefile)+'.fits') for ch in chiptag]
        wtest = [os.path.exists(f) for f in wavefiles]
        if np.sum(wtest) < 3: 
            if not silent: 
                print('halt: problems with wavelength file '+wavefile)
            #import pdb; pdb.set_trace() 
            return [],[]
         
    # Wait if another process is working on this
    #lockfile = outdir+load.prefix+'1D-'+baseframeid
    #if localdir: 
    #    lockfile = localdir+'/'+load.prefix+'1D-'+baseframeid
    onedfile = os.path.join(outdir,load.prefix+outtype+'-a-'+baseframeid+'.fits')
    lock.lock(onedfile,unlock=unlock)
    #lockfile = outdir+load.prefix+'1D-'+str(framenum) # lock file
    #if localdir: 
    #    lockfile = localdir+'/'+load.prefix+'1D-'+str(framenum)+'.lock' 
    #else: 
    #    lockfile = outdir+load.prefix+'1D-'+str(framenum)+'.lock' 
    #if not unlock and not clobber:
    #    while os.path.exists(lockfile):
    #        print('Waiting for lockfile '+lockfile)
    #        time.sleep(10)
    #else: 
    #    if os.path.exists(lockfile): 
    #        os.remove(lockfile)
    #
    #if os.path.exists(os.path.dirname(lockfile))==False:
    #    os.makedirs(os.path.dirname(lockfile))
    #open(lockfile,'w').close()

    
    # Since final ap1dwavecal requires simultaneous fit of all three chips, and
    #  this required final output to be put off until after all chips are done,
    #  all 3 need to be done here if any at all, so that data from all chips is loaded
    # Output files
    # (ap1X: .fits.fz when ApLoad writes 1X compressed, ApLoad.fz_write)
    outsuffix = '.fits'
    if outtype in getattr(load,'fz_write',()):
        outsuffix += '.fz'
    outfiles = [outdir+load.prefix+outtype+'-'+ch+'-'+baseframeid+outsuffix for ch in chiptag]  # output file
    outtest = [os.path.exists(f) for f in outfiles]
    if np.sum(outtest)==3 and not clobber:
        print(outdir+load.prefix+outtype+'-'+baseframeid+outsuffix+' already exists and clobber not set')
        lock.lock(onedfile,clear=True)
        return [],[]

    # Lock the file
    lock.lock(onedfile,lock=True)

    
    #--------------------------------
    # Looping through the three chips
    #--------------------------------
    output = None
    outmodel = None
    outstr = None
    ifirst = 0 
    for i in range(len(chips)): 
        t1 = time.time()
        ichip = chips[i]   # chip index, 0-first chip
        ifile = files[ichip] 
             
        # The chip structure
        frame1 = frame[chiptag[ichip]]
        chstr = {'header':frame1[0].header,'flux':frame1[1].data,'err':frame1[2].data,
                 'mask':frame1[3].data}
             
        # Chip trace filename
        ipsffile = psffiles[ichip] 
        iepsffile = epsffiles[ichip] 
             
        # Output file
        outfile = outdir+load.prefix+'1D-'+chiptag[ichip]+'-'+baseframeid+'.fits'  # output file output file 
             
        if not silent: 
            if i > 0 : 
                print('')
            print(' processing chip '+chiptag[ichip]+' - '+os.path.basename(ifile))
            print('  psf file = '+ipsffile)
         
             
        # Fix the bad pixels and "unfixable" pixels
        #------------------------------------------
        if fixbadpix:
            chstr = ap2dproc_fixpix(chstr)
             
        ###################################################################
        # Need to remove the littrow ghost and secondary ghost here!!!!!!!!
        ###################################################################
        
        # Restore the trace structure
        tracestr = fits.getdata(ipsffile,1)
             
        # Fibers to extract
        if fibers is not None and (extract_type==1 or extract_type==2 or recenterfit): 
            if max(fibers) > len(tracestr)-1: 
                error = 'max(fibers) is larger than the number of fibers in psf file.' 
                if not silent: 
                    print('halt: '+error)
                #import pdb; pdb.set_trace() 
                return 
             
        # Measuring the trace shift
        if recenterfit:
            im = chstr['flux']
            sz = im.shape
            npix = sz[1] 
            nfibers = len(tracestr) 
            # The red chip has problems on the left side,
            #  so use columns farther to the right
            if ichip == 0: 
                xmid = npix*0.75 
            else: 
                xmid = npix*0.5 
                 
            medspec = np.median(im[xmid-50:xmid+50,:],dim=1) 
            gdpix , = np.where(medspec > 0.5*max(medspec),ngdpix) 
            if ngdpix <= 20: 
                # We're probably trying to process a dark as object or flat
                # I'm not sure if 20 is the right number but seems to work with darks
                if not silent: 
                    print('no signal was seen on any fibers for chip ',ichip)
                xshift = 0.0
            else: 
                medht = np.median(medspec[gdpix]) > 0.5*max(medspec) 
                         
                tpar = fltarr(nfibers*3) 
                yfib = fltarr(nfibers) 
                for l in range(nfibers): 
                    yfib[l]=poly(xmid,tracestr[l].coef) 
                     
                tpar[0:3*nfibers-3:3] = medht 
                #tpar[1:3*nfibers-2:3] = xsol[xmid,:]tpar[1:3*nfibers-2:3] = xsol[xmid,:] 
                tpar[1:3*nfibers-2:3] = yfib 
                #tpar[2:3*nfibers-1:3] = np.median(sigma2[xmid,:])tpar[2:3*nfibers-1:3] = np.median(sigma2[xmid,:]) 
                tpar[2:3*nfibers-1:3] = 1.0 #1.51.5 
                x = findgen(npix) 
                temp = gfunc(x,tpar) 
                mask1d = int(medspec > 0.5*max(medspec)) 
                #xcorlb,temp,medspec,20,xsh,mask=mask1dxcorlb,temp,medspec,20,xsh,mask=mask1d 
                         
                lag = findgen(9)-4 
                xc = c_correlate(temp,medspec*mask1d,lag) 
                bestind = first_el(maxloc(xc)) 
                fitlo = (bestind-2) > 0 
                fithi = (bestind+2) < 20 
                estimates = [xc[bestind],lag[bestind],1,np.median(xc)] 
                yfit = mpfitpeak(lag[fitlo:fithi],xc[fitlo:fithi],par,nterms=4,gaussian=True,positive=True,estimates=estimates) 
                xshift = par[1] 
                 
                if not silent: 
                    print('recentering shift = %.3f ' % xshift)
                    
                # this is an ADDITIVE offset!
                 
        # Calculate the trace shift ln2level header values
        if recenterln2: 
            head_psf = headfits(ipsffile,exten=0) 
            ln2level_psf = head_psf['ln2level']
            ln2level_im = chstr['header']['ln2level']
                    
            if nln2level_psf > 0 and nln2level_im > 0:
                # The slope of trace shift vs. ln2level is (from green chip):  0.0117597
                # Fits from check_traceshift.def 
                # linear: coef=[ -1.02611, 0.0117597]
                # quadratic:  coef=[-3.33460, 0.0613117, -0.000265449]
                # A higher LN2LEVEL shifts the fibers DOWNWARDS
                xshift = (ln2level_im - ln2level_psf) * (-0.0117597) 
                if not silent : 
                    print('Recentering shift = %.3f' % xshift)

                # this is an ADDITIVE offset!
                         
            # Don't have ln2levels
            else: 
                if nln2level_psf == 0 and not silent: 
                    print('Do NOT have header LN2LEVEL for PSF exposure')
                if nln2level_im == 0 and not silent: 
                    print('Do NOT have header LN2LEVEL for this exposure')
                if not silent: 
                    print('CANNOT calculate fiber shift from LN2LEVEL in headers')
                 
        # Reset the zeropoint threshold using the reference pixels
        if refpixzero: 
            medref = np.median( [ chstr.flux[:,0:3], transpose(chstr.flux[0:3,:]), chstr.flux[:,2044:2047], transpose(chstr.flux[2044:2047,:]) ]) 
            if not silent: 
                print('setting image zeropoint using reference pixels.  subtracting ',str(medref))
                chstr['flux'] -= medref 
                 
        # Initialize the output header
        #-----------------------------
        head = chstr['header']
        head['LONGSTRN'] = 'OGIP 1.0'    # allows us to use long/continued strings     
        head['PSFFILE'] = ipsffile,' PSF file used' 
        leadstr = 'AP2D: ' 
        pyvers = sys.version.split()[0]
        head['V_APRED'] = plan.getgitvers(),'APOGEE software version' 
        head['APRED'] = load.apred,'APOGEE Reduction version' 
        head['HISTORY'] = leadstr+time.asctime()
        import socket
        #head['HISTORY'] = leadstr+os.getlogin()+' on '+socket.gethostname()
        head['HISTORY'] = leadstr+getpass.getuser()+' on '+socket.gethostname()
        import platform
        head['HISTORY'] = leadstr+'Python '+pyvers+' '+platform.system()+' '+platform.release()+' '+platform.architecture()[0]
        # add reduction pipeline version to the header
        head['HISTORY'] = leadstr+' APOGEE Reduction Pipeline Version: '+load.apred
        head['HISTORY'] = leadstr+'Output file:'
        head['HISTORY'] = leadstr+' HDU1 - Image (ADU)'
        head['HISTORY'] = leadstr+' HDU2 - Error (ADU)'
        if (extract_type == 1): 
            head['HISTORY'] = leadstr+' HDU3 - Flag mask (bitwise OR combined)'
            head['HISTORY'] = leadstr+'        1 - bad pixels'
            head['HISTORY'] = leadstr+'        2 - cosmic ray'
            head['HISTORY'] = leadstr+'        4 - saturated'
            head['HISTORY'] = leadstr+'        8 - unfixable'
        else: 
            head['HISTORY'] = leadstr+' HDU3 - Flag mask'
            head['HISTORY'] = leadstr+'        0 - good pixels'
            head['HISTORY'] = leadstr+'        1 - bad pixels'
        if wavefile is not None:
            head['HISTORY'] = leadstr+' HDU4 - Wavelengths (Ang)'
            head['HISTORY'] = leadstr+' HDU5 - Wavelength coefficients'
             
        outstr = None
        ymodel = None
                 
        # Extraction type
        #----------------
                     
        # Boxcar extraction
        #------------------
        if extract_type==1:
            if not silent: 
                print('Using Boxcar Extraction')

            raise ValueError('Not Translated yet')
                 
            # Update header
            head['HISTORY'] = leadstr+'Extract_type=1 - Using Boxcar Extraction'
            head['EXTRTYPE'] = 1,'Extraction Type' 
                     
            # Recenter, shift the traces recenter, shift the traces 
            if recenterfit or recenterln2: 
                tracestr['coef'][0] += xshift 
                tracestr['gaussy'] += xshift 
                if recenterfit and not recenterln2: 
                    head['HISTORY'] = leadstr+' /RECENTERFIT set, shifting traces by %0.3f' % xshift
                if keyword_set(recenterln2) : 
                    head['HISTORY'] = leadstr+' /RECENTERLN2 set, shifting traces by %0.3f' % xshift
                     
            # Extract the fibers
            outstr = apextract(chstr,tracestr,fibers=fibers)
            
        # PSF image extraction
        #---------------------
        elif extract_type==2:
            if not silent: 
                print('Using PSF Image Extraction')
             
            raise ValueError('Not Translated yet')

            # Load the PSF image
            psfim,head_psfim = fits.getdata(ipsffile,2,header=True)
                 
            # Update header
            head['HISTORY'] = leadstr+'Extract_type=2 - Using PSF Image extraction'
            head['EXTRTYPE'] = 2,'Extraction Type' 
                 
            # Recenter, shift the traces and the psf image
            if keyword_set(recenterfit) or keyword_set(recenterln2): 
                tracestr.coef[0] += xshift 
                tracestr.gaussy += xshift 
                psfim0 = psfim 
                psfim = imdrizzle(psfim0,0.0,xshift)  # shift the image with imdrizzle
                if keyword_set(recenterfit) and not keyword_set(recenterln2) : 
                    head['HISTORY'] = leadstr+' /RECENTERFIT set, shifting traces by %0.3f' % xshift
                if keyword_set(recenterln2) : 
                    head['HISTORY'] = leadstr+' /RECENTERLN2 set, shifting traces by %0.3f' % xshift
                 
            # Extract the fibers
            outstr,ymodel = apextractpsf(chstr,tracestr,psfim,model=ymodel,fibers=fibers)
             
        # Gaussian psf fitting
        #---------------------
        #   Maybe use the idlspec2d extraction code for this
        elif extract_type==3:
            if not silent: 
                print('Esing Gaussian PSF fitting Extraction')

            raise ValueError('Not Translated yet')
            
            # Update header
            head['HISTORY'] = leadstr+'Extract_type=3 - Using Gaussian PSF fitting Extraction'
            head['EXTRTYPE'] = 3,'Extraction Type' 
             
            # The idlspec2d programs expect the fibers to run along the y
            # transposing the arrays for now
             
            # Get the idlspec2d-style trace and widthset information
            tset_coeff,tset_head = fits.getdata(ipsffile,3,header=True)
            tset = {'func':str(tset_head['func']),'xmin':tset_head['xmin'],
                    'xmax':tset_head['xmax'],'coeff':tset_coeff} 
            wset_coeff,wset_head = fits.getdata(ipsffile,4,header=True)
            widthset = {'func':str(wset_head['func']),'xmin':wset_head['xmin'],
                        'xmax':wset_head['xmax'],'coeff':wset_coeff} 
            proftype = wset_head.get('proftype') 
             
            # Get the trace and sigma arrays
            ycen,xsol,xx,sigma2 = None,None,None,None
            traceset2xy, tset, ycen, xsol 
            traceset2xy, widthset, xx, sigma2 
             
            # Get the images ready
            img = frame[ichip]['flux'].astype(float).T
            ivar = ( 1.0/frame[ichip]['err'].astype(float)**2 ).T
            mask = frame[ichip]['mask'].T
            mask = 1-( ((mask and 1) == 1) or ((mask and 4) == 4) or ((mask and 8) == 8) ) 
             
            # Recenter the traces
            if recenterfit or recenterln2: 
                # Need to add this to the traces
                xsol += xshift 
                if recenterfit and not recenterln2: 
                    head['HISTORY'] = leadstr+' /recenterfit set, shifting traces by %0.3f' % xshift
                if recenterln2: 
                    head['HISTORY'] = leadstr+' /recenterln2 set, shifting traces by %0.3f' % xshift
             
            #-------------------------------------------------------------
            # Extract the spectra
            #-------------------------------------------------------------
            # since the gaussian is not a good fit use a lower
            #  order background
            npoly = npolyback 
            wfixed = [1]   # keep the sigmas fixed
            if fitsigma:
                wfixed = [1,1]  # fit sigma 
         
            # Only extract fibers
            if len(fibers) > 0: 
                xsol = xsol[:,fibers] 
                sigma2 = sigma2[:,fibers] 
         
            #splog, 'extracting arc'splog, 'extracting arc' 
            ymodel = ap_extract_image(img, ivar, xsol, sigma2,
                                   flux, fluxivar, proftype=proftype,
                                   wfixed=wfixed, highrej=highrej,
                                   lowrej=lowrej, npoly=npoly, relative=1,
                                   reject=[0.1, 0.6, 0.6],
                                   mask=mask,chisq=chisq)
             
            # transpose the model
            ymodel = ymodel.T
             
            # Create outstr
            #  bad pixels have fluxivar=0, they are given high err
            #  mask make it: 0-good, 1-bad
            outstr = {'flux':flux, 'err':1/(np.sqrt(np.maximum(fluxivar,1e-12))), 'mask':fluxivar.astype(int)*0} 
            outstr['mask'] = (fluxivar == 0)  # pixels with fluxivar=0 are bad
            # negative pixels
            #bd , = np.where(outstr.flux < 0,nbd)
            #if nbd > 0:
            #  outstr.flux[bd] = 0
            #  outstr.err[bd] = 1e6
            #  outstr.mask[bd] = 1  # maybe give this a different value
            # 
            # Fix reference pixels
            outstr['flux'][0:4,:] = 0 
            outstr['flux'][2040:2048,:] = 0 
            outstr['err'][0:4,:] = BADERR 
            outstr['err'][2040:2048,:] = BADERR 
            outstr['mask'][0:4,:] = 1 
            outstr['mask'][2040:2048,:] = 1 
         
        # Empirical PSF Extraction
        #-------------------------
        if extract_type==4:
            if not silent: 
                print('Using Empirical PSF extraction')
            # Copied from holtz/approcess.pro
            if epsffiles[ichip] != savedepsffiles[ichip]:
                # Load Empirical PSF data
                if not silent:
                    print('Loading empirical PSF data from '+iepsffile)
                epsf = psf.loadepsf(iepsffile)
                # Save for later
                epsfchip[ichip] = epsf
                savedepsffiles[ichip] = epsffiles[ichip] 
            else:
                epsf = epsfchip[ichip]
            if fibers is None:
                #fibers = [e['fiber'] for e in epsf]
                fibers = np.arange(len(epsf))
         
            # Update header
            head['HISTORY'] = leadstr+'Extract_type=4 - Using Empirical PSF Extraction'
            head['EXTRTYPE'] = 4,'Extraction Type' 
         
            # Recenter, shift the traces and the psf image
            if recenterfit or recenterln2: 
                # Shift the image with imdrizzle
                for l in range(len(epsf)): 
                    epsf[l]['img'] = imdrizzle(epsf[l]['img'],0.0,xshift) 
         
                if recenterfit and not recenterln2: 
                    head['HISTORY'] = leadstr+' /recenterfit set, shifting traces by %.3f' % xshift
                if recenterln2: 
                    head['HISTORY'] = leadstr+' /recenterln2 set, shifting traces by %.3f' % xshift

            outstr,back,ymodel = psf.extract(chstr,epsf,outstr,scat=True)
     
        # Model PSF extraction
        #---------------------
        elif extract_type==5:
            if not silent: 
                print('Using Model PSF extraction')
         
            # Update header
            head['HISTORY'] = leadstr+'Extract_type=5 - Model PSF Extraction'
            head['EXTRTYPE'] = 5,'Extraction Type' 

            if modelpsffile is None:
                raise ValueError('Need Model PSF file for Model PSF Extraction')
            modelpsfid = os.path.basename(modelpsffile)
            modelpsffile1 = load.filename('PSFModel',num=modelpsfid,chip=chiptag[i])
            head['HISTORY'] = 'Model PSF file: '+modelpsffile1
            tracefile = load.filename('ETrace',num=int(psfframeid),chip=chiptag[i])
            chstr['header'] = head
            epsffile1 = epsffiles[i]
            trace2dfile = load.filename('2D',num=int(psfframeid),chip=chiptag[i])
            # Created the 2D EPSF
            outstr,back,ymodel,epsf = psf.extractwing(chstr,modelpsffile1,epsffile1,tracefile,trace2dfile)
            head = outstr['header']
            # Save the EPSF file
            outepsffile = outdir+load.prefix+'EPSFmodel-'+chiptag[i]+'-'+baseframeid+'.fits'  # output file
            #print('Saving EPSF file to '+outepsffile)
            #psf.saveepsf(outepsffile,epsf)
            # add chi-squared to header, mask bad pixels?
            
        # Add chi-squared to header
        if extract_type==4 or extract_type==5:
            goodmask = ((np.asarray(chstr['mask']).astype(np.int64) & PIXBADVAL) == 0)   # mask bad pixels (int64: NumPy 2 will not mix the bad value with int16)
            ngoodpix = np.sum(goodmask)
            chisq = np.nansum((chstr['flux'][goodmask]-ymodel[goodmask])**2 / chstr['err'][goodmask]**2)
            rchisq = chisq / ngoodpix  # reduced chi-squared
            # Update header
            head['CHISQ'] = chisq, 'chi-squared of 2Dmodel fit'
            head['RCHISQ'] = rchisq, 'reduced chi-squared of 2D model fit'
            head['NGOODPIX'] = ngoodpix, 'good pixels'
            head['HISTORY'] = leadstr+'Chi-squared of 2D model fit is {:.2f}'.format(chisq)
            head['HISTORY'] = leadstr+'Reduced chi-squared = {:.4f} with {:d} good pixels'.format(rchisq,ngoodpix)
            print('2D Model fit: chisq={:.2f}  reduced chisq={:.4f}  {:d} pixels'.format(chisq,rchisq,ngoodpix))
            
        t2 = time.time()

        
        # Do the fiber-to-fiber throughput corrections and relative
        #   flux calibration
        #----------------------------------------------------------
        if fluxcalfile is not None:
            # restore the relative flux calibration correction file
            if not silent: 
                print('Flux calibrating with ',os.path.dirname(fluxcalfile)+'/'+load.prefix+'Flux-'+os.path.basename(fluxcalfile))
            fluxcalfiles = [os.path.dirname(fluxcalfile)+'/'+load.prefix+'Flux-'+ch+'-'+os.path.basename(fluxcalfile)+'.fits' for ch in chiptag]
            fluxcal,fluxcal_head = fits.getdata(fluxcalfiles[ichip],header=True)
            outstr['flux'] /= fluxcal.T          # correct flux
            bderr = (outstr['err'] == BADERR) 
            nbd = np.sum(bderr)
            outstr['err'] /= fluxcal.T           # correct error
            if np.sum(bderr) > 0: 
                outstr['err'][bderr] = BADERR 
            bd = (np.isfinite(outstr['flux']) == False)
            nbd = np.sum(bd)
            if nbd > 0: 
                outstr['flux'][bd] = 0. 
                outstr['err'][bd] = BADERR 
                outstr['mask'][bd] = 1 
 
            # Update header
            head['HISTORY'] = leadstr+'Flux Calibrating the spectra with:'
            head['HISTORY'] = leadstr+fluxcalfiles[ichip]
            head['FLUXFILE'] = fluxcalfile,' Flux Calibration file used' 
 
        # Response curve calibration
        #---------------------------
        if responsefile is not None: 
            # Restore the relative flux calibration correction file
            if not silent: 
                print('response calibrating with ',os.path.dirname(responsefile)+'/'+load.prefix+'flux-'+os.path.basename(responsefile))
            responsefiles = [os.path.dirname(responsefile)+'/'+load.prefix+'response-'+ch+'-'+os.path.basename(responsefile)+'.fits' for ch in chiptag]
            response,response_head = fits.getdata(responsefiles[ichip],header=True)
 
            sz = outstr['flux'].shape
            outstr['flux'] *= response.reshape(-1,1) + np.zeros(sz[1])      # correct flux
            bderr = (outstr['err'] == BADERR)
            outstr['err'] *= response.reshape(-1,1) + np.zeros(sz[1])       # correct error
            if np.sum(bderr) > 0: 
                outstr['err'][bderr] = BADERR 
 
            # Update header
            head['HISTORY'] = leadstr+'Applying response function:'
            head['HISTORY'] = leadstr+responsefiles[ichip]
            head['RESPFILE'] = responsefile,' Response file used' 
 
        # Adding wavelengths
        #-------------------
        if wavefile is not None:
            # wavefiles (one per chip) were set when the inputs were checked
            if not silent: 
                print('Adding wavelengths from ',os.path.dirname(wavefile)+'/'+load.prefix+'Wave-'+os.path.basename(wavefile))
            # Get the wavelength calibration data
            wcoef,whead = fits.getdata(wavefiles[ichip],1,header=True)
            wim,whead2 = fits.getdata(wavefiles[ichip],2,header=True)
            # this is now fixed in the apwave files this is now fixed in the apwave files 
            #wim = transpose(wim)  # want it [npix, nfibers]wim = transpose(wim)   want it [npix, nfibers] 
 
            head['HISTORY'] = leadstr+'Adding wavelengths from'
            head['HISTORY'] = leadstr+wavefiles[ichip]
            head['WAVEFILE'] = wavefile,' Wavelength Calibration file' 
            head['WAVEHDU'] = 5,' Wavelength coef HDU' 
    
        # Add header to structure
        outstr['header'] = head
 
        # Add fibers to structure
        if fibers is not None:
            outstr['fibers'] = fibers
 
        # Output the 2D model spectrum
        if ymodel is not None:
            modelfile = outdir+load.prefix+'2Dmodel-'+chiptag[ichip]+'-'+baseframeid+'.fits'  # model output file
            if not silent: 
                print('Writing 2D model to: ',modelfile)
            hdu = fits.HDUList()
            hdu.append(fits.PrimaryHDU(ymodel.astype(np.float32)))
            hdu[0].header['EXTNAME'] = 'PSFMODEL'
            hdu.writeto(modelfile,overwrite=True)
            hdu.close()
            #    # compress model and 2D image done in ap2d
            #    if keyword_set(compress):
            #      os.remove(modelfile+'.fz',/allow_nonexistent
            #      spawn,'fpack -d -y '+modelfile 
            #      origfile = outdir+load.prefix+'2D-'+chiptag[ichip]+'-'+framenum+'.fits'
            #      if os.path.exists(origfile):
            #        os.remove(origfile+'.fz',/allow_nonexistent
            #        spawn,'fpack -d -y '+origfile

        # Add to output structure
        if ifirst == 0: 
            output = {ichip:outstr}
            if ymodel is not None: 
                outmodel = {ichip:ymodel}
            ifirst = 1 
        else: 
            output[ichip] = outstr
            if ymodel is not None:
                outmodel[ichip] = ymodel

  
    # Now we have output structure with three chips, each with tags header, flux, err, mask
 
    # Add wavelength information
    #---------------------------
    # As IDL ap1dwavecal with /noshift: the wavelengths come from the
    # wavelength calibration. With skywave, the sky-line shift is applied
    # after the ap1D files are written (wave.getskywave, as bin/ap1dwavecal).
    if wavefile is not None:
        for ichip in output:
            wcoef = fits.getdata(wavefiles[ichip],1).astype(float)   # [nfiber, ncoef]
            wim = fits.getdata(wavefiles[ichip],2).astype(float)     # [nfiber, npix]
            output[ichip]['wcoef'] = wcoef.T
            output[ichip]['wavelength'] = wim.T
    frame_wave = output

 
    # Write output file
    #------------------
    if not nowrite:
 
        for i in range(len(chips)): 
            ichip = chips[i]   # chip index, 0-first chip
            # output file
            outfile = outfiles[ichip]
            if not silent: 
                print('writing output to: ',outfile)
 
            if outlong and not silent:
                print('Saving flux/err as long instead of float')
 
            # frame_wave is keyed by chip index when there is no wavelength
            # step (chips=[1] -> {1: ...}); by position otherwise.
            chipout = (frame_wave[ichip] if isinstance(frame_wave, dict)
                       and ichip in frame_wave else chipout)

            # The "1D" layout of datamodel: FLUX, ERROR, MASK and, with a
            # wavelength solution, WAVELENGTH and WAVECOEF.  chipout arrays
            # are [npix, nfiber]; the files and ChipFrame are [nfiber, npix].
            flux = chipout['flux']
            err = errout(chipout['err'])
            if outlong:
                flux = np.round(flux).astype(int)
                err = np.round(err).astype(np.int32)
            else:
                flux = flux.astype(np.float32)
                err = err.astype(np.float32)
            # ap1D files have always had the last chip's header (head);
            # an ap1X gets its own chip's.
            chiphead = chipout['header'] if outtype=='1X' else head
            if header_cards:
                chiphead = chiphead.copy()
                for key,val in header_cards.items():
                    chiphead[key] = val
            chip1d = ChipFrame(flux=flux.T, err=err.T,
                               mask=chipout['mask'].astype(np.int16).T, header=chiphead)
            if outlong:
                chip1d.io.dtypes.update(flux=flux.dtype, err=err.dtype)
            if extract_type != 1:
                # Mask values, not bits, for the other extraction types.
                mhead = fits.Header()
                mhead['CTYPE1'] = 'Pixel'
                mhead['CTYPE2'] = 'Fiber'
                mhead['EXTNAME'] = 'MASK'
                mhead['BUNIT'] = 'Flag Mask'
                mhead['HISTORY'] = 'Explanation of flag mask'
                mhead['HISTORY'] = ' 0 - good pixels'
                mhead['HISTORY'] = ' 1 - bad pixels'
                chip1d.io.headers['mask'] = mhead
            if wavefile is not None:
                chip1d.wavelength = chipout['wavelength'].T
                chip1d.wcoef = chipout['wcoef'].astype(float)

            # Write the data to disk
            if outtype=='1X':
                # Atomically, and without leaving a file of the other
                # suffix (.fits / .fits.fz) behind
                for f in (outfile, outfile[:-3] if outfile.endswith('.fz') else outfile+'.fz'):
                    if f!=outfile and os.path.exists(f): os.remove(f)
                write_atomic(chip1d, "1X", outfile)
            else:
                if os.path.exists(outfile): os.remove(outfile)  # make sure there's nothing there
                dm.write_files(chip1d, "1D", outfile)

    # Sky-line wavelength shift (IDL ap2dproc /skywave)
    if wavefile is not None and skywave and not nowrite and outtype=='1D':
        waveid = int(os.path.basename(wavefile))
        if not silent:
            print('Sky-line wavelength correction with waveid ',waveid)
        # The ap1D just written, in outdir (a builder's work directory or the
        # exposures directory)
        stddir = os.path.dirname(load.filename('1D',num=int(baseframeid)))
        indir = None if os.path.normpath(outdir)==os.path.normpath(stddir) else outdir
        wave.getskywave(int(baseframeid),waveid,vers=load.apred,telescope=load.telescope,
                        indir=indir)

    # Remove the lock file
    lock.lock(onedfile,clear=True)
    #if os.path.exists(lockfile):
    #    os.remove(lockfile)
 
    if not silent:
        print('AP2DPROC finished')

    return frame_wave,outmodel


def _plan_fiberid(planstr,key):
    """ Return a plan's fixfiberid/badfiberid value, or None if absent or null/none."""
    value = planstr.get(key)
    if isinstance(value,str) and value.strip().lower() in ('null','none'):
        return None
    return value


def _frame_psfid(planstr,j):
    """
    Return the trace PSF id for frame j of a plan (planstr['APEXP'][j]).

    If that frame's psfid is 0 and the plan has a model PSF, the PSF id
    is taken from the model PSF name (sparseid-psfid); it is stored back
    into the frame's APEXP row.
    """
    apexp = planstr['APEXP']
    psfid = int(apexp['psfid'][j])
    if psfid==0 and 'modelpsf' in planstr.keys():
        # modelpsf name is sparseid-psfid
        psfid = int(str(planstr['modelpsf']).split('-')[-1])
        apexp['psfid'][j] = psfid
        print('psfid=0, using modelpsf='+str(psfid)+' instead')
    return psfid



def extraction_key(psfid,modelpsf,exttype):
    """ A short hash of the extraction part of a recipe (R2DXKEY card).

    The 2d step re-extracts an exposure only when this changes.
    """
    text = 'psfid={:d};modelpsf={:s};exttype={:d}'.format(
        int(psfid),'' if modelpsf in (None,0,'0','') else str(modelpsf),int(exttype))
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def compress_2dmodel(num,load):
    """ fpack an exposure's ap2Dmodel files, as ap2d has always done.

    ApLoad names the ap2Dmodel with .fz.  As before: if such a file exists,
    it is fpacked again (fpack -D -Y) after removing any .fz.fz, and an
    ap2D .fits.fz is removed.
    """
    chiptag = ['a','b','c']
    files = list(load.filename('2D',num=num,chip=chiptag).values())
    modfiles = list(load.filename('2Dmodel',num=num,mjd=load.cmjd(num),chip=chiptag).values())
    for jj in range(len(files)): 
        if os.path.exists(files[jj]): 
            if os.path.exists(files[jj]+'.fz'): os.remove(files[jj]+'.fz')
        if os.path.exists(modfiles[jj]): 
            if os.path.exists(modfiles[jj]+'.fz'): os.remove(modfiles[jj]+'.fz')
            sout = subprocess.run(['fpack','-D','-Y',modfiles[jj]],shell=False)


def extract(num,load,recipe,outdir=None,clobber=False,unlock=False,
            remove_ap1d=True,compress=True):
    """ The 2d step for one exposure: extract its ap2D into its ap1X.

    1. Take psfid, modelpsf and exttype from the recipe.
    2. Check the inputs: the ap2D, the apPSF and, for exttype 5, the
       model PSF.  If one is missing, return status
       'missing_input'; a calibration is never built here.
    3. If the ap1X exists with this extraction key (R2DXKEY), skip it
       (status 'skipped'), unless clobber.
    4. Extract with ap2dproc (outtype '1X': no flux calibration, no
       wavelengths), each chip with its own header.
    5. Delete the exposure's ap1D, which no longer matches its ap1X
       (rule 3; calib1d remakes it).
    6. Compress the ap2Dmodel files.

    Parameters
    ----------
    num : int
       Exposure number.
    load : ApLoad
    recipe : dict or plan.recipe.Recipe
       psfid, modelpsf (None for none) and exttype (4, or 5 with a model PSF).
    outdir : str, optional
       Directory of the ap1X (a builder's work directory).  Default: the
       exposures directory; then also the ap1D is deleted (remove_ap1d).
    clobber : bool, optional
       Extract even if the ap1X is up to date.
    unlock : bool, optional
       Remove a lock file first.
    remove_ap1d : bool, optional
       Step 5.  Default True.
    compress : bool, optional
       Step 6.  Default True.

    Returns
    -------
    dict
       status : 'success', 'skipped', 'missing_input' or 'failed'
       reason : str
       files : list of str, the ap1X files
       key : str, the extraction key
    """
    from .calib1d import _rget
    chiptag = ['a','b','c']
    num = int(num)
    psfid = int(_rget(recipe,'psfid',0))
    modelpsf = _rget(recipe,'modelpsf')
    if modelpsf in (0,'0',''):
        modelpsf = None
    exttype = int(_rget(recipe,'exttype',5 if modelpsf is not None else 4))
    key = extraction_key(psfid,modelpsf,exttype)
    out = {'status':'success','reason':'','files':[],'key':key}

    # 2. The inputs
    missing = []
    files2d = list(load.filename('2D',num=num,chip=chiptag).values())
    missing += [f for f in files2d if not os.path.exists(f)]
    tracefiles = list(load.filename('PSF',num=psfid,chip=chiptag).values())
    tracetest = [os.path.exists(t) for t in tracefiles]
    missing += [t for t,e in zip(tracefiles,tracetest) if not e]
    if np.sum(tracetest)==3:
        # As before, only a note: apPSFs have fewer than 300 traces when
        # fibers are missing (e.g. 298 on 61381)
        for t in tracefiles:
            ntrace = len(fits.getdata(t,1))
            if ntrace != 300:
                print('note: tracefile '+t+' has '+str(ntrace)+' traces, not 300')
    modelpsffile = None
    if modelpsf is not None:
        modelpsffiles = list(load.filename('PSFModel',num=modelpsf,chip=chiptag).values())
        missing += [f for f in modelpsffiles if not os.path.exists(f)]
        modelpsffile = os.path.dirname(modelpsffiles[0])+'/'+str(modelpsf)
    if len(missing)>0:
        out.update(status='missing_input',reason=' '.join(missing))
        return out

    # 3. Up to date?
    if outdir is None:
        outdir = os.path.dirname(load.filename('1D',num=num))
    os.makedirs(outdir,exist_ok=True)
    suffix = '.fits.fz' if '1X' in getattr(load,'fz_write',()) else '.fits'
    xfiles = [os.path.join(outdir,load.prefix+'1X-'+ch+'-%08d' % num + suffix) for ch in chiptag]
    out['files'] = xfiles
    if not clobber and np.all([os.path.exists(f) for f in xfiles]):
        if all(fits.getheader(f,0).get('R2DXKEY')==key for f in xfiles):
            print(os.path.basename(xfiles[0])+' is up to date')
            out['status'] = 'skipped'
            return out

    # 4. Extract
    inpfile = os.path.dirname(files2d[0])+'/{:08d}'.format(num)
    tracefile = os.path.dirname(tracefiles[0])+'/%08d' % psfid
    cards = {'FILETYPE':'APOGEE 1D extraction, uncalibrated',
             'R2DXKEY':(key,'extraction key'),
             'R2DPSF':(psfid,'trace PSF (apPSF) ID'),
             'R2DMPSF':('' if modelpsf is None else str(modelpsf),'model PSF ID'),
             'R2DEXTT':(exttype,'extraction type')}
    ap2dproc(inpfile,tracefile,exttype,load=load,outdir=outdir,unlock=unlock,
             modelpsffile=modelpsffile,clobber=True,compress=True,outtype='1X',
             header_cards=cards)
    if not np.all([os.path.exists(f) for f in xfiles]):
        out.update(status='failed',reason='ap2dproc wrote no ap1X')
        return out

    # 5. The ap1D no longer matches its ap1X
    if remove_ap1d:
        for ch in chiptag:
            base = os.path.join(outdir,load.prefix+'1D-'+ch+'-%08d.fits' % num)
            for f in (base,base+'.fz'):
                if os.path.exists(f): os.remove(f)

    # 6. Compress the 2D model
    if compress:
        compress_2dmodel(num,load)
    return out


def ap2d(planfiles,verbose=False,clobber=False,exttype=4,mapper_data=None,
         calclobber=False,psflibrary=False,unlock=False):  
    """
    This program processes 2D APOGEE spectra.  It extracts the
    spectra.

    The plan-file shim over the 2d and calib1d steps: for each plan it
    checks (and, as before, makes with makecal) the calibrations, then
    for each frame runs extract() (ap1X) and calib1d.run() (ap1D).  The
    choices are today's, per plan: the plan's apFlux (none for missing
    files), no wavelengths for cal and extra plans, and FPI lines when the
    plan has an FPI calibration and the FPI fibers of the plan's last
    frame are lit, else sky lines.

    Parameters
    ----------
    planfiles : str or list
        Input list of plate plan files
    exttype : int
        Extraction type.  Default is 4.           
    mapper_data : str, optional
        Directory for mapper data.
    verbose : boolean, optional
        Print a lot of information to the screen.  Default is False.
    clobber : boolean, optional
        Overwrite existing files (ap1D).  Default is False.
    calclobber : boolean, optional
        Overwrite existing daily calibration files (apPSF, apFlux).
           Default is False.
    psflibrary : boolean, optional
        Use the PSF library.  Default is False.
    unlock : boolean, optional
        Delete lock file and start fresh.  Default is False.

    Returns
    -------
    1D extracted spectra are output.  Three files for each exposure.

    Example
    -------

    out = ap2d(planfile)

    Written by D.Nidever  Mar. 2010
    Modifications: J. Holtzman 2011+
    Translated to python by D. Nidever 2022
    """
          
    from . import calib1d     # (calib1d imports this module)
    savedepsffiles = [' ',' ',' '] 
    epsfchip = 0 
 
    t0 = time.time() 
 
    nplanfiles = np.array(planfiles).size
    if nplanfiles==1 and type(planfiles) is not list:
        planfiles = [planfiles]

    print('' )
    print('Running AP2D')
    print('')
    print(str(nplanfiles)+' plan files')
 
    chiptag = ['a','b','c'] 
    wavefile,responsefile = None,None
 
    #-------------------------------------------
    # loop through the unique plate observations
    #-------------------------------------------
    for i in range(nplanfiles): 
        t1 = time.time() 
        planfile = planfiles[i] 
        print('' )
        print('=====================================================================')
        print(str(i+1)+'/'+str(nplanfiles)+'  processing plan file '+planfile)
        print('=====================================================================')
 
        # Load the plan file
        #-------------------
        print('')
        print('Plan file information:')
        planstr = plan.load(planfile,np=True)
        if planstr is None:
            continue
 
        load = apload.ApLoad(apred=planstr['apred_vers'],telescope=planstr['telescope'])
        logfile = load.filename('Diag',plate=planstr['plateid'],mjd=planstr['mjd'])


        # Make sure PSFID exists
        if 'psfid' not in planstr.keys():
            planstr['psfid'] = 0
        # Add PSFID tag to planstr APEXP structure
        if 'psfid' not in planstr['APEXP'].dtype.names:
            apexp = planstr['APEXP']
            apexp = dln.addcatcols(apexp,np.dtype([('psfid',int)]))
            planstr['APEXP'] = apexp
            
        if 'modelpsf' in planstr.keys():
            modelpsf = planstr['modelpsf']
        else:
            modelpsf = 0
 
        # Use domeflat/quartzflat PSF library
        #------------------------------------
        # if (1) no PSFID set in planfile or PSFID=0, or (2) psflibrary parameter
        # set in planfile, or (3) /psflibrary keyword is set.  
        if 'psflibrary' in planstr.keys():
            planpsflibrary = planstr['psflibrary']
        else: 
            planpsflibrary = None
        if (psflibrary or planstr['psfid']==0 or planpsflibrary) and modelpsf==0:
            usepsflibrary = True
        else:
            usepsflibrary = False
        if usepsflibrary:
            print('Using PSF library')
            # You can do "domeflattrace --mjdplate" where mjdplate could be
            # e.g. 59223-9244, or "domeflattrace --planfile", with absolute
            # path of planfile
            # force single domeflat if a short visit or domelibrary=='single'
            observatory = planstr['telescope'][0:3]
            if str(psflibrary) == 'single' or str(planpsflibrary) == 'single' or len(planstr['APEXP']) <= 3:
                cmd = ['psflibrary',observatory,'--planfile',planfile,'--apred',load.apred,'--s']
            else:
                cmd = ['psflibrary',observatory,'--planfile',planfile,'--apred',load.apred]
            out = subprocess.check_output(cmd,shell=False)
            out = out.decode().split('\n')
            nout = len(out) 
            # parse the output parse the output 
            lo = dln.grep(out,'^PSF FLAT RESULTS:',index=True)[0]
            hi = np.where((np.char.array(out)=='') & (np.arange(nout) > lo))[0][0]
            if lo == -1 or hi == -1: 
                print('Problem running psflibrary for '+planfile+'. Skipping this planfile.')
                continue 
            outarr = [o.split() for o in out[lo+1:hi]]
            ims = np.array([int(o[0]) for o in outarr])
            psfflatims = np.array([int(o[1]) for o in outarr])
            # update planstr
            vals,ind1,ind2 = np.intersect1d(planstr['APEXP']['name'],ims,return_indices=True)
            planstr['APEXP']['psfid'][ind1] = psfflatims[ind2] 
            planstr['psfid'] = psfflatims[0]
        else: 
            planstr['APEXP']['psfid'] = planstr['psfid']
 
        # Don't extract dark frames
        if 'platetype' in planstr.keys():
            if planstr['platetype'] == 'dark' or planstr['platetype'] == 'intflat' :
                print('Not extracting Dark or internalflat frames')
                continue
 
        # Try to make the required calibration files (if not already made)
        # Then check if the calibration files exist
        #-------------------------------------------------
 
        # apPSF files
        if planstr['sparseid'] != 0:
            if load.product_exists('sparse', planstr['sparseid']):
                print(load.filename('Sparse',num=planstr['sparseid'])+' already made')
            else:
                sout = subprocess.run(['makecal','--sparse',str(planstr['sparseid']),
                                       '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)
        if planstr['fiberid'] != 0: 
            if load.product_exists('fiber', planstr['fiberid']):
                print(load.filename('ETrace',num=planstr['fiberid'])+' already made')
            else:
                sout = subprocess.run(['makecal','--fiber',str(planstr['fiberid']),
                                       '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)
        if 'psfid' in planstr.keys() and planstr['psfid'] != 0:
            if load.product_exists('psf', planstr['psfid']):
                print(load.filename('PSF',num=planstr['psfid'])+' already made')
            else:
                cmd = ['makecal','--psf',str(planstr['psfid']),'--vers',load.apred,
                       '--telescope',str(planstr['telescope'])]
                if calclobber:
                    cmd += ['--clobber']
                sout = subprocess.run(cmd,shell=False)
            tracefiles = load.filename('PSF',num=planstr['psfid'])
            tracefiles = [tracefiles.replace('PSF-','PSF-'+ch+'-') for ch in chiptag]
            tracefile = os.path.dirname(tracefiles[0])+'/%08d' % int(planstr['psfid'])
            tracetest = [os.path.exists(t) for t in tracefiles]
            if np.sum(tracetest) != 3:
                bd1, = np.where(np.array(tracetest)==False)
                nbd1 = len(bd1)
                if nbd1>0:
                    print('halt: '+','.join(np.array(tracefiles)[bd1])+' not found')
                    #import pdb; pdb.set_trace()
                    return
                for ichip in range(2+1): 
                    p = fits.getdata(tracefiles[ichip],1)
                    if len(p) != 300: 
                        print( 'halt: tracefile '+','.join(np.array(tracefiles)[ichip])+' does not have 300 traces')
 
        # apWave files : wavelength calibration
        waveid = int(planstr['waveid'])
        if 'platetype' in planstr.keys():
            if planstr['platetype'] == 'cal' or planstr['platetype'] == 'extra': 
                waveid = 0 
        if waveid > 0: 
            # This is now normally a dailywave with the MJD name  
            if int(waveid) < 1e7:
                wfile = load.filename('Wave',num=planstr['waveid'])[0:-13]+str(planstr['waveid'])+'.fits'
                wavefiles = [wfile.replace('Wave-','Wave-'+ch+'-') for ch in chiptag]
                exists = [os.path.exists(f) for f in wavefiles]
                if np.sum(exists)==3:
                    print(wfile+' already made')
                else:
                    sout = subprocess.run(['makecal','--dailywave',str(waveid),
                                           '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)
            else:
                if load.product_exists('wave', planstr['waveid']):
                    print(load.filename('Wave',num=planstr['waveid'])+' already made')
                else:
                    sout = subprocess.run(['makecal','--multiwave',str(waveid),
                                           '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)

        # FPI calibration file
        if 'fpi' in planstr.keys():
            fpiid = int(planstr['fpi'])
        else: 
            fpiid = 0 
 
        # apFlux files : since individual frames are usually made per plate
        if int(planstr['fluxid']) != 0: 
            if load.product_exists('flux', planstr['fluxid']):
                print(load.filename('Flux',num=planstr['fluxid'])+' already made')
            else:
                #makecal,flux=planstr.fluxid,psf=planstr.psfid,clobber=calclobber 
                cmd = ['makecal','--flux',str(planstr['fluxid']),'--psf',str(planstr['psfid']),
                       '--vers',load.apred,'--telescope',str(planstr['telescope'])]
                if calclobber:
                    cmd += ['--clobber']
                sout = subprocess.run(cmd,shell=False)
            fluxfiles = load.filename('Flux',num=planstr['fluxid'])
            fluxfiles = [fluxfiles.replace('Flux-','Flux-'+ch+'-') for ch in chiptag]
            fluxfile = os.path.dirname(fluxfiles[0])+'/%08d' % int(planstr['fluxid'])
            fluxtest = [os.path.exists(f) for f in fluxfiles]
            fludtest = True if np.sum(fluxtest)==3 else False
            if np.sum(fluxtest) != 3: 
                bd1, = np.where(np.array(fluxtest)==False)
                nbd1 = len(bd1)
                if nbd1 > 0: 
                    print('halt: '+str(np.array(fluxfiles)[bd1])+' not found')
                    #import pdb; pdb.set_trace()
                    return
        else:
            fluxtest = False 
 
        # apResponse files
        #  these aren't used anymore
        if 'responseid' not in planstr.keys():
            planstr['responseid'] = 0
        if int(planstr['responseid']) != 0: 
            if load.product_exists('response', planstr['responseid']):
                print(load.filename('Response',num=planstr['responseid'])+' exists already')
            else:
                sout = subprocess.run(['makecal','--response',str(planstr['responseid']),
                                       '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)
            responsefiles = list(load.filename(
                'Response', num=planstr['responseid'], chip=chiptag).values())
            responsefile = os.path.dirname(responsefiles[0])+'/%08d' % planstr['responseid']
            responsetest = [os.path.exists(f) for f in responsefiles]
            if np.sum(responsetest) != 3:
                bd1 , = np.where(np.array(responsetest)==False)
                nbd1 = len(bd1)
                if nbd1 > 0 : 
                    print('halt: '+' '.join(np.array(responsefiles)[bd1])+' not found')
                    #import pdb; pdb.set_trace()
                    return
                    
        # Model PSF files
        if 'modelpsf' in planstr.keys():
            if load.product_exists('modelpsf', planstr['modelpsf']):
                print(load.filename('PSFModel',num=planstr['modelpsf'])+' exists already')
            else:
                sout = subprocess.run(['makecal','--modelpsf',str(planstr['modelpsf']),
                                       '--vers',load.apred,'--telescope',str(planstr['telescope'])],shell=False)
            print('Using Model PSF: '+str(modelpsf))
            modelpsffiles = list(load.filename('PSFModel',num=planstr['modelpsf'],
                                               chip=chiptag).values())
            modelpsffile = os.path.dirname(modelpsffiles[0])+'/'+str(planstr['modelpsf'])
            modelpsftest = [os.path.exists(t) for t in modelpsffiles]
            exttype = 5
            if np.sum(modelpsftest) != 3:
                bd1, = np.where(np.array(modelpsftest)==False)
                nbd1 = len(bd1)
                if nbd1 > 0: 
                    print('halt: '+' '.join(np.array(modelpsffiles)[bd1])+' not found')
                    return
        else:
            modelpsffile = None


        # Are we using sky lines for wavelength solution?
        plugmap = 0
        skywave = False
        if 'platetype' in planstr.keys():
            #if planstr['platetype'] == 'cal' or fpiid == 0:
            if planstr['platetype'] == 'cal':
                skywave = False
            else: 
                skywave = True 
        #if 'platetype' in planstr.keys():
        #    if planstr['platetype'] == 'sky': 
        #        plugmap = 0
            
            
        # Load the Plug Plate Map file
        #-----------------------------
        # only need it if we are using skylines for the wavelength solution
        if 'platetype' in planstr.keys() and skywave:
            if planstr['platetype'] == 'cal' or planstr['platetype'] == 'extra' or planstr['platetype'] == 'single':
                plugmap = 0 
            else:
                # only need plugmap if we are using sky lines for wavelength calibration
                print('')
                print('plug map file information:')
                plugfile = planstr['plugmap']
                fixfiberid = _plan_fiberid(planstr,'fixfiberid')
                badfiberid = _plan_fiberid(planstr,'badfiberid')
                # we only need the information on sky fibers
                plugmap = platedata.getdata(planstr['plateid'],planstr['mjd'],load.apred,load.telescope,
                                            plugid=planstr['plugmap'],fixfiberid=fixfiberid,badfiberid=badfiberid,
                                            mapper_data=mapper_data,noobject=True)
                if plugmap is None:
                    print('halt: error with plugmap: ',plugfile)
                    return
                plugmap['mjd'] = planstr['mjd']   # enter mjd from the plan file
 
        # Are there enough files
        nframes = len(planstr['APEXP']) 
        if nframes < 1: 
            print('no frames to process')
            continue
                                            
        # Process each frame: the 2d step (extract -> ap1X), then the
        # calib1d step (ap1X -> ap1D).  This is the plan-file shim over
        # extract() and calib1d.run(); it makes the choices today's ap2d
        # made, per plan.
        #-------------------------------------------------------------
        recipes = []
        for j in range(nframes):
            # The PSF of frame j (each frame can have its own, e.g. from the PSF library)
            psfid = _frame_psfid(planstr,j)
            framenum = int(planstr['APEXP']['name'][j])
            okay = (load.exists('R', num=framenum,chip=chiptag) and
                    load.exists('2D', num=framenum,chip=chiptag))
            if okay==False:
                files = list(load.filename('2D',num=framenum,chip=chiptag).values())
                print('halt: there is a problem with files: '+' '.join(files))
                return

            print('') 
            print('-------------------------------------------')
            print(str(j+1)+'/'+str(nframes)+'  processing frame number >>'+'{:08d}'.format(framenum)+'<<')
            print('-------------------------------------------')

            # The extraction part of the recipe
            recipe = {'num':framenum, 'mjd':int(planstr['mjd']), 'psfid':psfid,
                      'modelpsf':planstr['modelpsf'] if modelpsffile is not None else None,
                      'exttype':exttype}
            # The calibration part: the plan's apFlux (none if it is missing,
            # or for flux frames), wavelengths and shift (below)
            if fluxtest==False or planstr['APEXP']['flavor'][j]=='flux':
                recipe['fluxid'] = 0
            else:
                recipe['fluxid'] = int(planstr['fluxid'])
            recipe['responseid'] = int(planstr['responseid'])
            res = extract(framenum,load,recipe,clobber=clobber,unlock=unlock)
            if res['status'] not in ('success','skipped'):
                print('halt: '+res['status']+' '+res['reason'])
                return
            recipes.append(recipe)

        # Wavelengths, with the shift from FPI or sky lines (as ap1dwavecal
        # did).  Plan-compatible: the FPI-or-sky choice is made once for the
        # plan, from the FPI-fiber flux of its last frame.
        shift = 'none'
        shiftwaveid = 0
        skyrows, nosky = None, True
        if int(waveid) > 0 or int(fpiid) > 0: 
            print('Wavelength calibrating the frames (calib1d)')

            # Check if there is FPI flux in the 2 fibers (of the last frame)
            if fpiid > 0: 
                last = calib1d.run(recipes[-1]['num'],load,recipes[-1],shift='none',
                                   strict=False,write=False)
                if last['status']!='success':
                    print(last['reason'])
                    return
                head0 = last['frame']['b'][0].header
                medbfluxnread = calib1d.fpi_flux(last['frame']['b'][1].data,head0['nread'],
                                                 load.telescope)
                # flux/nreads ~65 for FPI (chip b)  
                if medbfluxnread < calib1d.FPI_MINFLUX: 
                    print('FPIID is set but not enough flux in the 2-FPI fibers.  Using sky lines instead!')
                    fpiid = 0 

            if fpiid > 0:  # use FPI lines
                shift = 'fpi'
            else:  # use sky lines (the plan's waveid, as ap1dwavecal)
                shiftwaveid = int(str(planstr['waveid']).strip("'")) if planstr.get('waveid') else 0
                fps = int(planstr['mjd']) > 59556
                skyrows, nosky = wave.sky_rows(planstr,load,fps=fps,nosky=not skywave,
                                               inst=load.instrument)
                shift = 'sky'
                if shiftwaveid <= 0:
                    # ap1dwavecal's skycal can't run without a waveid
                    print('No waveid for the sky-line wavelengths: ap1D files without wavelengths')
                    shift = 'none'

        # Calibrate each frame
        dirname = os.path.dirname(planfile)
        if dirname == '': dirname = '.'
        plots = wave.SkyShiftPlots(dirname)
        plot = None
        for j,recipe in enumerate(recipes):
            recipe['fpiid'] = int(fpiid) if shift=='fpi' else 0
            recipe['waveid'] = shiftwaveid if shift=='sky' else 0
            print('frame: ', recipe['num'])
            res = calib1d.run(recipe['num'],load,recipe,shift=shift,skyrows=skyrows,
                              nosky=nosky,strict=False)
            if res['status']!='success':
                print('halt: '+res['status']+' '+res['reason'])
                return
            # The sky-line QA plots of ap1dwavecal
            if shift=='sky' and not nosky:
                plot = dirname+'/plots/skypixshift-'+str(recipe['num'])+'-airglow'
                if res['shift_ok']:
                    plots.frame(j,str(recipe['num']),res['linestr'],res['use'],res['w'],
                                shiftwaveid,plot)
        plots.finish(plot)

        utils.writelog(logfile,'AP2D: '+os.path.basename(planfile)+(' %.1f' % (time.time()-t1)))
 
    del epsfchip 

    print('AP2D finished')
    dt = time.time()-t0 
    print('dt = %.1f sec' % dt)
  
 
 
