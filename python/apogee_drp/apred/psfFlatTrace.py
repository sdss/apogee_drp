import sys
import pdb
import glob
import os
import subprocess
import math
import time
import pdb
import fitsio
import numpy as np
from pathlib import Path
from astropy.io import fits, ascii
from astropy.table import Table,vstack
from astropy.time import Time
from astropy import units as u
from astropy.coordinates import SkyCoord
from numpy.lib.recfunctions import append_fields, merge_arrays
from astropy import units as astropyUnits
from scipy.signal import medfilt2d as ScipyMedfilt2D
from apogee_drp.utils import plan,apload,yanny,plugmap,platedata,bitmask,peakfit
from apogee_drp.apred import wave
from dlnpyutils import utils as dln
from sdss_access.path import path
import matplotlib.pyplot as plt
import matplotlib
from astropy.convolution import convolve, Box1DKernel
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, MaxNLocator
import matplotlib.ticker as ticker
import matplotlib.colors as mplcolors
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from mpl_toolkits.axes_grid1.colorbar import colorbar
from scipy.signal import medfilt, convolve, argrelextrema, find_peaks
from scipy.signal.windows import boxcar


###################################################################################################
# The dome and quartz flat trace tables of the monitor
# (monitor/<instrument>DomeFlatTrace-all.fits, QuartzFlatTrace-all.fits),
# read by apred/monitor.py.  They were also the PSF library's lookup table
# (findBestFlatSequence, bin/psflibrary); the PSF library was removed in M9
# of docs/design/ap2d-stage.md: the PSFs come from the night's recipe.
###################################################################################################

def makeLookupTable(apred='daily', telescope='apo25m', imtype='QuartzFlat', medianrad=100, append=True, mjdstart=56580):

    start_time = time.time()

    chips = np.array(['a','b','c'])
    nchips = len(chips)
    nfibers = 300

    instrument = 'apogee-n'
    inst = 'N'
    prefix = 'ap'
    if telescope == 'lco25m':
        instrument = 'apogee-s'
        inst = 'S'
        prefix = 'as'
    fil = os.path.abspath(__file__)
    codedir = os.path.dirname(fil)
    datadir = os.path.dirname(os.path.dirname(os.path.dirname(codedir))) + '/data/domeflat/'
    refpix = ascii.read(datadir + 'refpix' + inst + '.dat')

    apodir = os.environ.get('APOGEE_REDUX') + '/' + apred + '/'
    mdir = apodir + 'monitor/'

    # Output file name
    outfile = mdir + instrument + imtype + 'Trace-all.fits'
    print('Output file = ' + os.path.basename(outfile))

    expdir5 = apodir + 'exposures/' + instrument + '/'
    expdir4 = '/uufs/chpc.utah.edu/common/home/sdss/apogeework/apogee/spectro/redux/dr17/exposures/' + instrument + '/'

    # Read in the exposure summary file and restrict to either dome or quartz
    exp = fits.getdata(mdir + instrument + 'Exp.fits')
    if mjdstart is None:
        gd, = np.where(exp['IMAGETYP'] == imtype)
    else:
        gd, = np.where((exp['IMAGETYP'] == imtype) & (exp['MJD'] >= mjdstart))
    #gd, = np.where((exp['IMAGETYP'] == imtype) & (exp['MJD'] > 59560))
    exp = exp[gd]
    nexp = len(exp)
    nexptr = str(nexp)

    # Default option to append new values rather than remake the entire file
    if append:
        clib = fitsio.read(outfile)
        gd, = np.where(exp['NUM'] > np.max(clib['PSFID']))
        if len(gd) < 1:
            print(os.path.basename(outfile) + ' is already up-to-date.')
            return
        else:
            exp = exp[gd]
            nexp = len(exp)
            nexptr = str(nexp)
            print('Adding ' + str(nexp) + ' exposures to ' + os.path.basename(outfile) + '.')
    else:
        print('Running code on ' + nexptr + ' ' + imtype + ' exposures.')
    print('Estimated runtime: ' + str(int(round(3.86*nexp))) + ' seconds.\n')

    #pdb.set_trace()
    # Lookup table structure.
    dt = np.dtype([('PSFID',           np.int32),
                   ('PLATEID',         np.int32),
                   ('CARTID',          np.int16),
                   ('DATEOBS',         str, 23),
                   ('MJD',             np.int32),
                   ('EXPTIME',         np.float64),
                   ('NREAD',           np.int16),
                   ('ROTPOS',          np.float64),
                   ('SEEING',          np.float64),
                   ('AZ',              np.float64),
                   ('ALT',             np.float64),
                   ('IPA',             np.float64),
                   ('FOCUS',           np.float64),
                   ('DITHPIX',         np.float32),
                   ('LN2LEVEL',        np.float32),
                   ('RELHUM',          np.float32),
                   ('MKSVAC',          np.float32),
                   ('TDETTOP',         np.float32),
                   ('TDETBASE',        np.float32),
                   ('TTENTTOP',        np.float32),
                   ('TCLDPMID',        np.float32),
                   ('TGETTER',         np.float32),
                   ('TTLMBRD',         np.float32),
                   ('TLSOUTH',         np.float32),
                   ('TLNORTH',         np.float32),
                   ('TLSCAM2',         np.float32),
                   ('TLSCAM1',         np.float32),
                   ('TLSDETC',         np.float32),
                   ('TLSDETB',         np.float32),
                   ('TPGVAC',          np.float32),
                   ('TCAMAFT',         np.float32),
                   ('TCAMMID',         np.float32),
                   ('TCAMFWD',         np.float32),
                   ('TEMPVPH',         np.float32),
                   ('TRADSHLD',        np.float32),
                   ('TCOLLIM',         np.float32),
                   ('TCPCORN',         np.float32),
                   ('TCLDPHNG',        np.float32),
                   ('PIX0',            np.int16,   (nchips, nfibers)),
                   ('GAUSS_HEIGHT',    np.float64, (nchips, nfibers)),
                   ('E_GAUSS_HEIGHT',  np.float64, (nchips, nfibers)),
                   ('GAUSS_CENT',      np.float64, (nchips, nfibers)),
                   ('E_GAUSS_CENT',    np.float64, (nchips, nfibers)),
                   ('GAUSS_SIGMA',     np.float64, (nchips, nfibers)),
                   ('E_GAUSS_SIGMA',   np.float64, (nchips, nfibers)),
                   ('GAUSS_YOFFSET',   np.float64, (nchips, nfibers)),
                   ('E_GAUSS_YOFFSET', np.float64, (nchips, nfibers)),
                   ('GAUSS_FLUX',      np.float64, (nchips, nfibers)),
                   ('GAUSS_NPEAKS',    np.int16, nchips)])

    outstr = np.zeros(nexp, dtype=dt)

    # Loop over the dome flats
    for i in range(nexp):
        ttxt = '\n(' + str(i+1) + '/' + nexptr + '): '

        # Get values from master exposure table
        outstr['PSFID'][i] =   exp['NUM'][i]
        outstr['PLATEID'][i] = exp['PLATEID'][i]
        if type(exp['CARTID'][i]) != str: outstr['CARTID'][i] =  exp['CARTID'][i]
        outstr['DATEOBS'][i] = exp['DATEOBS'][i]
        outstr['MJD'][i] =     exp['MJD'][i]

        # Make sure there's a valid MJD
        if exp['MJD'][i] < 100: 
            print(ttxt + 'PROBLEM: MJD < 100 for ' + str(exp['NUM'][i]))
            continue

        # Find the ap2D files for all 3 chips
        twodFiles = glob.glob(expdir4 + str(exp['MJD'][i]) + '/' + prefix + '2D*' + str(exp['NUM'][i]) + '.fits')
        if len(twodFiles) < 1:
            twodFiles = glob.glob(expdir5 + str(exp['MJD'][i]) + '/' + prefix + '2D*' + str(exp['NUM'][i]) + '.fits')
            if len(twodFiles) < 1:
                print(ttxt + 'PROBLEM: ap2D files not found for exposure ' + str(exp['NUM'][i]) + ', MJD ' + str(exp['MJD'][i]))
                continue
        twodFiles.sort()
        twodFiles = np.array(twodFiles)

        if len(twodFiles) < 3:
            print(ttxt + 'PROBLEM: <3 ap2D files found for exposure ' + str(exp['NUM'][i]) + ', MJD ' + str(exp['MJD'][i]))
            continue
        else:
            print(ttxt + 'ap2D files found for exposure ' + str(exp['NUM'][i]) + ', MJD ' + str(exp['MJD'][i]))

        # Get ap2D header values
        hdr = fits.getheader(twodFiles[0])
        outstr['EXPTIME'][i] =  hdr['EXPTIME']
        outstr['NREAD'][i] =    hdr['NREAD']
        try: outstr['ROTPOS'][i] = hdr['ROTPOS']
        except: outstr['ROTPOS'][i] = -9999.999
        try: doutstr['SEEING'][i] =   hdr['SEEING']
        except: outstr['SEEING'][i] = -9999.999
        try: outstr['AZ'][i] =       hdr['AZ']
        except: outstr['AZ'][i] = -9999.999
        try: outstr['ALT'][i] =      hdr['ALT']
        except: outstr['ALT'][i] = -9999.999
        try: outstr['IPA'][i] =      hdr['IPA']
        except: outstr['IPA'][i] = -9999.999
        try: outstr['FOCUS'][i] =    hdr['FOCUS']
        except: outstr['FOCUS'][i] = -9999.999
        outstr['DITHPIX'][i] =  hdr['DITHPIX']
        outstr['LN2LEVEL'][i] = hdr['LN2LEVEL']
        outstr['RELHUM'][i] =   hdr['RELHUM']
        outstr['MKSVAC'][i] =   hdr['MKSVAC']
        outstr['TDETTOP'][i] =  hdr['TDETTOP']
        outstr['TDETBASE'][i] = hdr['TDETBASE']
        outstr['TTENTTOP'][i] = hdr['TTENTTOP']
        outstr['TCLDPMID'][i] = hdr['TCLDPMID']
        outstr['TGETTER'][i] =  hdr['TGETTER']
        outstr['TTLMBRD'][i] =  hdr['TTLMBRD']
        outstr['TLSOUTH'][i] =  hdr['TLSOUTH']
        outstr['TLNORTH'][i] =  hdr['TLNORTH']
        try: outstr['TLSCAM2'][i] =  hdr['TLSCAM2']
        except: outstr['TLSCAM2'][i] = -9999.999
        try: outstr['TLSCAM1'][i] =  hdr['TLSCAM1']
        except: outstr['TLSCAM1'][i] = -9999.999
        outstr['TLSDETC'][i] =  hdr['TLSDETC']
        outstr['TLSDETB'][i] =  hdr['TLSDETB']
        outstr['TPGVAC'][i] =   hdr['TPGVAC']
        outstr['TCAMAFT'][i] =  hdr['TCAMAFT']
        outstr['TCAMMID'][i] =  hdr['TCAMMID']
        outstr['TCAMFWD'][i] =  hdr['TCAMFWD']
        outstr['TEMPVPH'][i] =  hdr['TEMPVPH']
        outstr['TRADSHLD'][i] = hdr['TRADSHLD']
        outstr['TCOLLIM'][i] =  hdr['TCOLLIM']
        outstr['TCPCORN'][i] =  hdr['TCPCORN']
        outstr['TCLDPHNG'][i] = hdr['TCLDPHNG']

        try:
            # Loop over the chips
            for ichip in range(nchips):
                pix0 = np.array(refpix[chips[ichip]])

                # Slight corrections to reference pixel values for older apo25m dome flats
                pix0g = pix0
                if telescope == 'apo25m':
                    if exp['MJD'][i] < 56530:
                        if ichip == 0: pix0g = pix0g - 1
                    else:
                        if ichip == 0: pix0g = pix0g - 0.88
                        if ichip == 1: pix0g = pix0g - 0.78
                        if ichip == 2: pix0g = pix0g - 0.74
                if telescope == 'lco25m':
                    if (exp['MJD'][i] > 59120) & (exp['MJD'][i] <= 59150):
                        if ichip == 0: pix0g = pix0g - 1.113
                        if ichip == 1: pix0g = pix0g - 1.257
                        if ichip == 2: pix0g = pix0g - 1.350
                    if exp['MJD'][i] > 59150: 
                        if ichip == 0: pix0g = pix0g - 1.680
                        if ichip == 1: pix0g = pix0g - 1.773
                        if ichip == 2: pix0g = pix0g - 1.877

                # Initial gaussian fit
                gpeaks0 = gaussFitAll(infile=twodFiles[ichip], medianrad=medianrad, pix0=pix0g)

                # Run again to avoid hitting boundaries
                cen0 = gpeaks0['pars'][:, 1]
                bad, = np.where(np.isnan(cen0))
                cen0[bad] = pix0g[bad]
                gpeaks = gaussFitAll(infile=twodFiles[ichip], medianrad=medianrad, pix0=cen0)

                success, = np.where(gpeaks['success'] == True)
                print('  ' + os.path.basename(twodFiles[ichip]) + ': ' + str(len(success)) + ' successful Gaussian fits')

                outstr['PIX0'][i, ichip, :] =            pix0g
                outstr['GAUSS_HEIGHT'][i, ichip, :] =    gpeaks['pars'][:, 0]
                outstr['E_GAUSS_HEIGHT'][i, ichip, :] =  gpeaks['perr'][:, 0]
                outstr['GAUSS_CENT'][i, ichip, :] =      gpeaks['pars'][:, 1]
                outstr['E_GAUSS_CENT'][i, ichip, :] =    gpeaks['perr'][:, 1]
                outstr['GAUSS_SIGMA'][i, ichip, :] =     gpeaks['pars'][:, 2]
                outstr['E_GAUSS_SIGMA'][i, ichip, :] =   gpeaks['perr'][:, 2]
                outstr['GAUSS_YOFFSET'][i, ichip, :] =   gpeaks['pars'][:, 3]
                outstr['E_GAUSS_YOFFSET'][i, ichip, :] = gpeaks['perr'][:, 3]
                outstr['GAUSS_FLUX'][i, ichip, :] =      gpeaks['sumflux']
                outstr['GAUSS_NPEAKS'][i, ichip] =       len(success)
        except:
            print(' problem with exposure ' + str(exp['NUM'][i]))
            continue

    # Either append new results to master file, or create new master file

    if append:
        vstack([Table(clib), Table(outstr)]).write(outfile, overwrite=True)
    else:
        Table(outstr).write(outfile, overwrite=True)

    runtime = str("%.2f" % (time.time() - start_time))
    print("\nDone in " + runtime + " seconds.\n")

    return


###################################################################################################
# Function for fitting Gaussians to trace positions of all 300 fibers
###################################################################################################
def gaussFitAll(infile=None, medianrad=None, pix0=None):
    flux = fits.getdata(infile,1)
    error = fits.getdata(infile,2)
    npix = flux.shape[0]

    totflux = np.nanmedian(flux[:, (npix//2) - medianrad:(npix//2) + medianrad], axis=1)
    toterror = np.sqrt(np.nanmedian(error[:, (npix//2) - medianrad:(npix//2) + medianrad]**2, axis=1))
    gpeaks = peakfit.peakfit(totflux, sigma=toterror, pix0=pix0)
    #pars,perr = peakfit.gausspeakfit(totflux, sigma=toterror, pix0=pix0)

    #pdb.set_trace()

    return gpeaks


