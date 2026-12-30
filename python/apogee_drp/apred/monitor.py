import sys
import glob
import os
import subprocess
import math
import time
import numpy as np
from pathlib import Path
from astropy.io import fits, ascii
from astropy.table import Table, vstack
from astropy.time import Time
from astropy import units as u
from astropy.coordinates import SkyCoord
from numpy.lib.recfunctions import append_fields, merge_arrays
from astroplan import moon_illumination
from astropy.coordinates import SkyCoord
from astropy import units as astropyUnits
from scipy.signal import medfilt2d as ScipyMedfilt2D
from apogee_drp.utils import plan,apload,yanny,plugmap,platedata,bitmask
from apogee_drp.apred import wave
from apogee_drp.database import apogeedb
from dlnpyutils import utils as dln
from sdss_access.path import path
import pdb
import matplotlib.pyplot as plt
import matplotlib
from astropy.convolution import convolve, Box1DKernel
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, MaxNLocator
import matplotlib.ticker as ticker
import matplotlib.colors as mplcolors
from matplotlib import cm as cmaps
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from mpl_toolkits.axes_grid1.colorbar import colorbar
from datetime import date,datetime
from scipy.signal import medfilt2d
from scipy.optimize import curve_fit
import logging

logging.getLogger('matplotlib.font_manager').disabled = True

###############################################################################################
# Set up some basic plotting parameters
matplotlib.use('agg')
fontsize = 36
fsz = fontsize * 0.75
fsz90 = fontsize * 0.90
fsz85 = fontsize * 0.85
fsz80 = fontsize * 0.80
fsz75 = fontsize * 0.75
fsz70 = fontsize * 0.70
fsz65 = fontsize * 0.65
fsz60 = fontsize * 0.60
matplotlib.rcParams.update({'font.size':fontsize, 'font.family':'serif'})
bboxpar = dict(facecolor='white', edgecolor='none', alpha=1.0)
axwidth = 3
axthick = 3
axmajlen = 10
axminlen = 5
alf = 0.6
markersz = 1
colors = np.array(['midnightblue', 'deepskyblue', 'mediumorchid', 'red', 'orange'])[::-1]
colors1 = np.array(['k', 'b', 'r', 'gold'])
colors2 = np.array(['dodgerblue', 'seagreen', 'orange'])
fibers = np.array([10, 80, 150, 220, 290])[::-1]
nplotfibs = len(fibers)

###############################################################################################
''' MONITOR: Instrument monitoring plots and html '''
def monitor(instrument='apogee-n', apred='daily', clobber=True, makesumfiles=True, exptable=False,
            makeplots=True, makedomeplots=True, makequartzplots=True,
            makecomplots=False, fiberdaysbin=20, allv4=None, allv5=None):

    print("----> monitor starting")

    telescope = 'apo25m'
    prefix = 'ap'
    startFPS = 59555
    if instrument == 'apogee-s': 
        telescope = 'lco25m'
        prefix = 'as'
        startFPS = 59807

    chips = np.array(['blue','green','red'])
    nchips = len(chips)
    fibers = np.array([10,80,150,220,290])[::-1]
    nfibers = len(fibers)
    nlines = 2
    nquad = 4

    load = apload.ApLoad(apred=apred, telescope=telescope)

    # Establish  directories... hardcode sdss4/apogee2 for now
    specdir4 = '/uufs/chpc.utah.edu/common/home/sdss/dr17/apogee/spectro/redux/dr17/'
    sdir4 = specdir4 + 'monitor/' + instrument + '/'
    #specdir4 = '/uufs/chpc.utah.edu/common/home/sdss/apogeework/apogee/spectro/redux/current/'    

    specdir5 = os.environ.get('APOGEE_REDUX') + '/' + apred + '/'
    sdir5 = specdir5 + 'monitor/' + instrument + '/'

    # Read in the SDSS-IV/APOGEE2 summary files
    #allcal =  fits.open(specdir4 + instrument + 'Cal.fits')[1].data
    #alldark = fits.open(specdir4 + instrument + 'Cal.fits')[2].data
    #allexp =  fits.open(specdir4 + instrument + 'Exp.fits')[1].data
    #allsci =  fits.open(specdir4 + instrument + 'Sci.fits')[1].data
    #allepsf = fits.open(specdir4 + instrument + 'Trace.fits')[1].data

    if os.path.exists(specdir4 + instrument + 'Exp.fits'):
        allexp4 =  fits.getdata(specdir4 + instrument + 'Exp.fits')
    else:
        print(specdir4 + instrument + 'Exp.fits not found')
        allexp4 = None
    if os.path.exists(specdir4 + instrument + 'Sci.fits'):
        allsci4 =  fits.getdata(specdir4 + instrument + 'Sci.fits')
    else:
        print(specdir4 + instrument + 'Sci.fits not found')
        allsci4 = None
    #allsnr4 = fits.getdata(specdir5 + 'monitor/' + instrument + 'SNR_ap1-2.fits')

    # Read in the master summary files
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Cal.fits'):
        allcal =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Cal.fits', 1)
        try:
            alldark = fits.getdata(specdir5 + 'monitor/' + instrument + 'Cal.fits', 2)
        except:
            alldark = None
    else:
        print(specdir5 + 'monitor/' + instrument + 'Cal.fits not found')
        allcal = None
        alldark = None
        alldark = None
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Exp.fits'):
        allexp =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Exp.fits', 1)
    else:
        print(specdir5 + 'monitor/' + instrument + 'Exp.fits not found')
        allexp = None
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Sci.fits'):
        allsci =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Sci.fits', 1)
    else:
        print(specdir5 + 'monitor/' + instrument + 'Sci.fits not found')
        allsci = None
    allsnrfile = specdir5 + 'monitor/' + instrument + 'SNR.fits'

    if os.path.exists(allsnrfile): allsnr = fits.getdata(allsnrfile)
    else: print(instrument + 'SNR.fits not found')
    dtracefile = specdir5 + 'monitor/' + instrument + 'DomeFlatTrace-all.fits'
    if os.path.exists(dtracefile): dtrace = fits.getdata(dtracefile)
    else: print(instrument + 'DomeFlatTrace-all.fits not found')
    qtracefile = specdir5 + 'monitor/' + instrument + 'QuartzFlatTrace-all.fits'
    if os.path.exists(qtracefile): qtrace = fits.getdata(qtracefile)
    else: print(instrument + 'QuartzFlatTrace-all.fits not found')
    allepsffile = specdir5 + 'monitor/' + instrument + 'Trace.fits'
    if os.path.exists(allepsffile): allepsf = fits.getdata(allepsffile)
    else: print(instrument + 'Trace.fits not found')
    #badComObs = ascii.read(sdir5 + 'commisData2ignore.dat')

    if makesumfiles is True:

        ###########################################################################################
        # MAKE MASTER QACAL FILE
        # Append together the individual QAcal files

        files = glob.glob(specdir5 + 'cal/' + instrument + '/qa/*/*QAcal*.fits')
        if len(files) < 1:
            print("----> monitor: No QAcal files!")
        else:
            outfile = specdir5 + 'monitor/' + instrument + 'Cal.fits'
            print("----> monitor: Making " + os.path.basename(outfile))
            files = newSumFiles(files, outfile, allcal, 'MJD', lambda b: b.split('-')[-1].split('.')[0])
            
            # Make output structure and fill with APOGEE2 summary file values
            if allcal is not None:
                outstr = getQAcalStruct(allcal)
            else:
                outstr = None

            files.sort()
            files = np.array(files)
            nfiles = len(files)

            # Loop over SDSS-V files and add them to output structure
            Nadditions = 0
            for i in range(nfiles):
                data = fits.getdata(files[i])
                if outstr is not None:
                    check, = np.where(data['NAME'][0] == outstr['NAME'])
                else:
                    check = []
                if len(check) > 0:
                    #print("---->    monitor: skipping " + os.path.basename(files[i]))
                    continue
                else:
                    #if os.path.exists(files[i].replace('QAcal', 'QAdarkflat')):
                    print("---->    monitor: adding " + os.path.basename(files[i]) + " to master file")
                    newstr = getQAcalStruct(data)
                    if outstr is not None:
                        outstr = np.concatenate([outstr, newstr])
                    else:
                        outstr = newstr
                    Nadditions += 1

            if Nadditions > 0:
                writeCalFits(outfile, outstr, alldark)
                allcal = outstr
                print("----> monitor: Finished adding QAcal info to " + os.path.basename(outfile))
            else:
                print("----> monitor: Nothing to add to " + os.path.basename(outfile))

        ###########################################################################################
        # APPEND QADARKFLAT INFO TO MASTER QACAL FILE
        # Append together the individual QAdarkflat files

        files = glob.glob(specdir5 + 'cal/' + instrument + '/qa/*/*QAdarkflat*.fits')
        if len(files) < 1:
            print("----> monitor: No QAdarkflat files!")
        else:
            outfile = specdir5 + 'monitor/' + instrument + 'Cal.fits'
            print("----> monitor: Adding QAdarkflat info to " + os.path.basename(outfile))
            files = newSumFiles(files, outfile, alldark, 'MJD', lambda b: b.split('-')[-1].split('.')[0])

            # Make output structure and fill with APOGEE2 summary file values
            if alldark is not None:
                outstr = getQAdarkflatStruct(alldark)
            else:
                outstr = None
            
            files.sort()
            files = np.array(files)
            nfiles = len(files)

            # Loop over SDSS-V files and add them to output structure
            Nadditions = 0
            for i in range(nfiles):
                data = fits.getdata(files[i])
                if outstr is not None:
                    check, = np.where(data['NAME'][0] == outstr['NAME'])
                else:
                    check = []
                if len(check) > 0:
                    #print("---->    monitor: skipping " + os.path.basename(files[i]))
                    continue
                else:
                    #if os.path.exists(files[i].replace('QAdarkflat', 'QAcal')):
                    print("---->    monitor: adding " + os.path.basename(files[i]) + " to master file")
                    newstr = getQAdarkflatStruct(data)
                    if outstr is not None:
                        outstr = np.concatenate([outstr, newstr])
                    else:
                        outstr = newstr
                    Nadditions += 1

            if Nadditions > 0:
                writeCalFits(outfile, allcal, outstr)
                print("----> monitor: Finished adding QAdarkflat info to " + os.path.basename(outfile))
            else:
                print("----> monitor: Nothing to add to " + os.path.basename(outfile))

        ###########################################################################################
        # MAKE MASTER EXP FILE
        # Get long term trends from dome flats
        # Append together the individual exp files

        files = glob.glob(specdir5 + 'exposures/' + instrument + '/*/*exp.fits')
        if len(files) < 1:
            print("----> monitor: No exp files!")
        else:
            outfile = specdir5 + 'monitor/' + instrument + 'Exp.fits'
            print("----> monitor: Making " + os.path.basename(outfile))
            files = newSumFiles(files, outfile, allexp, 'MJD', lambda b: b.replace('exp.fits', ''))

            # Make output structure and fill with APOGEE2 summary file values
            if allexp is not None:
                outstr = getExpStruct(allexp)
            else:
                outstr = None

            files.sort()
            files = np.array(files)
            nfiles = len(files)

            # Loop over SDSS-V files and add them to output structure
            Nadditions = 0
            for i in range(nfiles):
                data = fits.getdata(files[i])
                nobs = len(data)
                try:
                    if outstr is not None:
                        check, = np.where(data['DATEOBS'][nobs-1] == outstr['DATEOBS'])
                    else:
                        check = []
                except:
                    print('---->    monitor: Problem with missing values in ' + os.path.basename(files[i]))
                    continue
                if len(check) < 1:
                    print("---->    monitor: adding " + str(nobs) + " exposures from " + os.path.basename(files[i]) + " to master file")
                    newstr = getExpStruct(data)
                    if outstr is not None:
                        outstr = np.concatenate([outstr, newstr])
                    else:
                        outstr = newstr
                    Nadditions += 1

                #for j in range(nobs):
                #    dataj = data[j]
                #    check, = np.where(dataj['DATEOBS'] == outstr['DATEOBS'])
                #    if len(check) > 0:
                        #print("---->    monitor: skipping " + os.path.basename(files[i]))
                #        continue
                #    else:

            if Nadditions > 0:
                Table(outstr).write(outfile, overwrite=True)
                print("----> monitor: Finished making " + os.path.basename(outfile))
            else:
                print("----> monitor: Nothing to add to " + os.path.basename(outfile))

        ###########################################################################################
        # MAKE MASTER TRACE FILE
        # Append together the individual QAcal files
        if os.path.exists(allepsffile): 
            files = glob.glob(specdir5 + 'cal/' + instrument + '/psf/' + prefix + 'EPSF-b-*.fits')
            if len(files) < 1:
                print("----> monitor: No apEPSF-b files!")
            else:
                outfile = specdir5 + 'monitor/' + instrument + 'Trace.fits'
                print("----> monitor: Making " + os.path.basename(outfile))

               # Make output structure and fill with APOGEE2 summary file values
                dt = np.dtype([('NUM',      np.int32),
                               ('MJD',      np.float64),
                               ('CENT',     np.float64),
                               ('LN2LEVEL', np.int32)])

                outstr = np.zeros(len(allepsf['NUM']), dtype=dt)

                outstr['NUM'] =      allepsf['NUM']
                outstr['MJD'] =      allepsf['MJD']
                outstr['CENT'] =     allepsf['CENT']
                outstr['LN2LEVEL'] = allepsf['LN2LEVEL']

                files.sort()
                files = np.array(files)
                nfiles = len(files)

                Nadditions = 0
                print(nfiles)
                for i in range(nfiles):
                    hdul = fits.open(files[i])
                    if len(hdul) < 250: continue
                    num = int(files[i].split('-')[3].split('.')[0])
                    if num == 2410059 or num == 22600009: continue
                    hdr = fits.getheader(files[i])
                    tmjd = hdr['JD-MID'] - 2400000.5
                    check, = np.where(tmjd == outstr['MJD'])
                    if len(check) == 0:
                        print("---->    monitor: reading " + os.path.basename(files[i]))
                        hdr = fits.getheader(files[i])
                        struct1 = np.zeros(1, dtype=dt)
                        struct1['NUM'] = num
                        struct1['MJD'] = tmjd
                        struct1['LN2LEVEL'] = hdr['LN2LEVEL']
                        #num = round(int(files[i].split('-b-')[1].split('.')[0]) / 10000)
                        #if num > 1000:
                        #    hdr = fits.getheader(files[i])
                        for j in range(144,156):
                            data = fits.getdata(files[i],j)
                            if data['FIBER'][0] == 150: 
                                struct1['CENT'] = np.squeeze(data['CENT'])[1000]
                        outstr = np.concatenate([outstr, struct1])
                        Nadditions += 1

                if Nadditions > 0:
                    Table(outstr).write(outfile, overwrite=True)
                    print("----> monitor: Finished making " + os.path.basename(outfile))
                else:
                    print("----> monitor: Nothing to add to " + os.path.basename(outfile))

        ###########################################################################################
        # MAKE MASTER apSNRsum FILE
        # Append together S/N arrays and other metadata from apPlateSum files

        if os.path.exists(allsnrfile) is False:
            outfile4 = specdir5 + 'monitor/' + instrument + 'SNR_ap1-2.fits'
            print("----> monitor: Making " + os.path.basename(outfile4))

            if allv4 is None:
                allv4path = '/uufs/chpc.utah.edu/common/home/sdss/dr17/apogee/spectro/aspcap/dr17/synspec_rev1/allVisit-dr17-synspec_rev1.fits'
                allv4 = fits.getdata(allv4path)

            gd, = np.where(allv4['TELESCOPE'] == telescope)
            allv4 = allv4[gd]
            vis = allv4['FIELD'] + '/' + allv4['PLATE'] + '/' + np.array(allv4['MJD']).astype(str) + '/'
            uvis,uind = np.unique(vis, return_index=True)
            uallv4 = allv4[uind]
            nvis = len(uvis)
            print('----> monitor:     adding data for ' + str(nvis) + ' pre-5 visits.')

            for i in range(nvis):
                plsum = specdir4 + 'visit/' + telescope + '/' + uvis[i] + prefix + 'PlateSum-' + uallv4['PLATE'][i] + '-' + str(uallv4['MJD'][i]) + '.fits'
                plsum = plsum.replace(' ', '')
                print('(' + str(i+1) + '/' + str(nvis) + '): ' + os.path.basename(plsum))
                if os.path.exists(plsum):
                    if i == 0:
                        outstr = getSnrStruct(instrument=instrument, plsum=plsum)
                    else:
                        newstr = getSnrStruct(instrument=instrument, plsum=plsum)
                        outstr = np.concatenate([outstr, newstr])
                else:
                    pdb.set_trace()

            Table(outstr).write(outfile4, overwrite=True)
            print("----> monitor: Finished making " + os.path.basename(outfile4))
            allsnr = fits.getdata(outfile4)

        #return

        outfile = specdir5 + 'monitor/' + instrument + 'SNR.fits'
        print("----> monitor: Making " + os.path.basename(outfile))

        if allv5 is None:
            allv5path = specdir5 + 'summary/allVisit-'+apred+'-'+telescope+'.fits'
            allv5 = fits.getdata(allv5path)

        #gd, = np.where((allv5['telescope'] == telescope) & (allv5['mjd'] >= np.max(allsnr4['MJD'])) & ((allv5['mjd'] < 59558) | (allv5['mjd'] >= 59595)))
        gd, = np.where((allv5['telescope'] == telescope) & (allv5['mjd'] >= np.max(allsnr['MJD'])))
        if len(gd) > 0:
            allv5 = allv5[gd]
            vis = allv5['field'] + '/' + allv5['plate'] + '/' + np.array(allv5['mjd']).astype(str) + '/'
            uvis,uind = np.unique(vis, return_index=True)
            uallv5 = allv5[uind]
            nvis = len(uvis)
            print('----> monitor: adding data for ' + str(nvis) + '  visits.')

            count = 0
            for i in range(nvis):
                #badcheck, = np.where((int(uallv5['plate'][i]) == badComObs['CONFIG']) & (uallv5['mjd'][i] == badComObs['MJD']))
                #if len(badcheck) > 0: continue
                plsum = specdir5 + 'visit/' + telescope + '/' + uvis[i] + prefix + 'PlateSum-' + uallv5['plate'][i] + '-' + str(uallv5['mjd'][i]) + '.fits'
                plsum = plsum.replace(' ', '')
                p, = np.where(os.path.basename(plsum) == allsnr['SUMFILE'])
                if len(p) < 1 and os.path.exists(plsum):
                    data1 = fits.getdata(plsum)
                    data2 = fits.getdata(plsum,2)
                    nexp = len(data1['IM'])
                    totexptime = np.sum(data1['EXPTIME'])
                    if nexp > 1 and totexptime > 900:
                        print("----> monitor: adding " + os.path.basename(plsum) + " (" + str(i+1) + "/" + str(nvis) + ")")
                        field = plsum.split(data1['TELESCOPE'][0] + '/')[1].split('/')[0]
                        for iexp in range(nexp):
                            if count == 0:
                                outstr = getSnrStruct2(data1, data2, iexp, field, os.path.basename(plsum), plsum=plsum)
                            else:
                                newstr = getSnrStruct2(data1, data2, iexp, field, os.path.basename(plsum), plsum=plsum)
                                if newstr is not None: outstr = np.concatenate([outstr, newstr])
                            count += 1

            if count > 0:
                out = vstack([Table(allsnr), Table(outstr)])
                out.write(outfile, overwrite=True)
                print("----> monitor: Finished making " + os.path.basename(outfile))
        else:
            print('No SDSS-V visits found!')

        ###########################################################################################
        # MAKE MASTER apPlateSum FILE
        # Get zeropoint info from apPlateSum files
        # Append together the individual apPlateSum files

        files = glob.glob(specdir5 + 'visit/' + telescope + '/*/*/*/' + prefix + 'PlateSum*.fits')
        if len(files) < 1:
            print("----> monitor: No apPlateSum files!")
        else:
            outfile = specdir5 + 'monitor/' + instrument + 'Sci.fits'
            print("----> monitor: Making " + os.path.basename(outfile))
            files = newSumFiles(files, outfile, allsci, ('PLATE', 'MJD'),
                                lambda b: '-'.join(b.replace('.fits', '').split('-')[1:3]))

            # Make output structure and fill with APOGEE2 summary file values
            if allsci is not None:
                outstr = getSciStruct(allsci)
            else:
                outstr = None
                
            files.sort()
            files = np.array(files)
            nfiles=len(files)

            # Loop over SDSS-V files and add them to output structure
            Nadditions = 0
            for i in range(nfiles):
                data = fits.getdata(files[i])
                if outstr is not None:
                    check, = np.where(data['DATEOBS'][0] == outstr['DATEOBS'])
                else:
                    check = []
                if len(check) > 0:
                    #print("---->    monitor: skipping " + os.path.basename(files[i]))
                    continue
                else:
                    print("---->    monitor: adding " + os.path.basename(files[i]) + " to master file")
                    newstr = getSciStruct(data)
                    if outstr is not None:
                        outstr = np.concatenate([outstr, newstr])
                    else:
                        outstr = newstr
                    Nadditions += 1

            if Nadditions > 0:
                Table(outstr).write(outfile, overwrite=True)
                print("----> monitor: Finished making " + os.path.basename(outfile))
            else:
                print("----> monitor: Nothing to add to " + os.path.basename(outfile))

    ###############################################################################################
    # Read in the SDSS-V summary files
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Cal.fits'):
        allcal =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Cal.fits')
        try:
            alldark = fits.getdata(specdir5 + 'monitor/' + instrument + 'Cal.fits',2)
        except:
            alldark = None
    else:
        allcal = None
        alldark = None
        print(specdir5 + 'monitor/' + instrument + 'Cal.fits not found')
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Exp.fits'):
        allexp =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Exp.fits')
    else:
        allexp = None
        print(specdir5 + 'monitor/' + instrument + 'Exp.fits not found')
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Sci.fits'):
        allsci =  fits.getdata(specdir5 + 'monitor/' + instrument + 'Sci.fits')
    else:
        allsci = None
        print(specdir5 + 'monitor/' + instrument + 'Sci.fits not found')
    if os.path.exists(specdir5 + 'monitor/' + instrument + 'Trace.fits'):
        allepsf = fits.getdata(specdir5 + 'monitor/' + instrument + 'Trace.fits')
    else:
        allepsf = None
        print(specdir5 + 'monitor/' + instrument + 'Trace.fits not found')
    # Read in the APOGEE2 Trace.fits file since the columns don't match between APOGEE2 and SDSS-V
    #allepsf = fits.getdata(specdir5 + 'monitor/' + instrument + 'Trace.fits',1)

    ###############################################################################################
    # Find the different cals
    thar, = np.where(allcal['THAR'] == 1)
    une, =  np.where(allcal['UNE'] == 1)
    qrtz, = np.where(allcal['QRTZ'] == 1)
    fpi, = np.where(allcal['FPI'] == 1)
    dome, = np.where(allexp['IMAGETYP'] == 'DomeFlat')
    qrtzexp, = np.where(allexp['IMAGETYP'] == 'QuartzFlat')
    if alldark is not None:
        dark, = np.where(alldark['EXPTYPE'] == 'DARK')
    else:
        dark = None
                         

    ###############################################################################################
    # MAKE THE MONITOR HTML
    outfile = specdir5 + 'monitor/' + instrument + '-monitor.html'
    print("----> monitor: Making " + os.path.basename(outfile))

    now = datetime.now()
    today = date.today()
    current_time = now.strftime("%H:%M:%S")
    current_date = today.strftime("%B %d, %Y")

    tit = instrument.upper() + ' Instrument Monitor'
    html = open(outfile, 'w')
    html.write('<HTML><HEAD><title>' + tit + '</title></head><BODY STYLE="background-color:LightGray;"></BODY>\n')
    html.write('<H1>' + tit + '</H1>\n')
    html.write('<P><I>last updated ' + current_date + ', ' + current_time + '</I></P>')
    html.write('<H4> Throughput: </H4>\n')
    html.write('<ul>\n')
    html.write('<li> <a href=#scisnr>Full pipeline S/N history</a>\n')
    qplotfile = specdir5 + 'monitor/' + instrument + '/quickredSNR.png'
    if os.path.exists(qplotfile): html.write('<li> <a href=#qsnr>Quickred S/N history</a>\n')
    html.write('<li> <a href=' + instrument + '/fiber/fiber_qrtz.html target="_blank">Fiber throughput from quartz lamp</a> (external page)\n')
    html.write('<li> <a href=' + instrument + '/fiber/fiber.html target="_blank">Fiber throughput from dome flats</a> (external page)\n')
    html.write('</ul>\n')
    html.write('<H4> Cals: </H4>\n')
    html.write('<ul>\n')
    html.write('<li> Quartz lamp <a href=#qflux>median flux</a>, <a href=#qtrace>line position</a>, <a href=#qfwhm>line FWHM</a>\n')
    html.write('<li> Dome flat <a href=#dflux>median flux</a>, <a href=#dtrace>line position</a>, <a href=#dfwhm>line FWHM</a>\n')
    html.write('<li> FPI <a href=#fpiflux>line flux</a>, <a href=#fpipos>line position</a>, <a href=#fpifwhm>line FWHM</a>\n')
    html.write('<li> ThAr <a href=#tflux>line flux</a>, <a href=#tpos>line position</a>, <a href=#tfwhm>line FWHM</a>\n')
    html.write('<li> UNe <a href=#uflux>line flux</a>, <a href=#upos>line position</a>, <a href=#ufwhm>line FWHM</a>\n')
    html.write('</ul>\n')
    html.write('<H4> Other: </H4>\n')
    html.write('<ul>\n')
    html.write('<li> <a href=#sciobs> Science observation history</a>\n')
    html.write('<li> <a href=#trace>ePSF Trace locations</a>\n')
    html.write('<li> <a href=#detectors> Detectors\n')
    html.write('<li> <a href=#sky> Sky brightness\n')
   # html.write('<li> <a href=' + instrument + '/flatflux.html target="_blank">Flat Field Relative Flux Plots</a>\n')
    html.write('<li> <a href=#zero>Plate zeropoints</a>\n')
    html.write('<li> <a href=' + instrument + '/expInfo_'+instrument+'.html target="_blank">Cal exposure info table</a> (external page)\n')
    html.write('</ul>\n')
    html.write('<HR>\n')

    # S/N Plots ######################################################################################################################
    html.write('<h3> <a name=scisnr></a> S/N history for H=10.6-11.0 stars</h3>\n')
    html.write('<A HREF=' + instrument + '/snhistory.png target="_blank"><IMG SRC=' + instrument + '/snhistory.png WIDTH=750></A>\n')
    html.write('<HR>\n')
    if os.path.exists(qplotfile): 
        html.write('<h3> <a name=qsnr></a> Quickred S/N history</h3>\n')
        html.write('<P> Green chip exposures only;   40 < NREADS < 50;   seeing > 0;   S/N > 0;  minimum of 10 stars with H between 10.0 and 11.5 </P>\n')
        html.write('<A HREF=' + instrument + '/quickredSNR.png target="_blank"><IMG SRC=' + instrument + '/quickredSNR.png WIDTH=750></A>\n')
        html.write('<HR>\n')

    # Quartz flat Plots ######################################################################################################################
    html.write('<h3> <a name=qflux></a> Quartz lamp median flux (per 10 reads; 1D). The legend gives fiber numbers. </h3>\n')
    html.write('<A HREF=' + instrument + '/qflux.png target="_blank"><IMG SRC=' + instrument + '/qflux.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<h3> <a name=qtrace></a> Quartz lamp trace position (2D Gaussian fitting). The legend gives fiber numbers.</h3>\n')
    html.write('<A HREF=' + instrument + '/qtrace.png target="_blank"><IMG SRC=' + instrument + '/qtrace.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<h3> <a name=qfwhm></a> Quartz lamp trace FWHM (2D Gaussian fitting). The legend gives fiber numbers. </h3>\n')
    html.write('<A HREF=' + instrument + '/qfwhm.png target="_blank"><IMG SRC=' + instrument + '/qfwhm.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    # Dome Flat Plots #################################################################################################################
    html.write('<H3> <a name=dflux></a> Dome flat median flux (1D). The legend gives fiber numbers. </H3>\n')
    html.write('<A HREF=' + instrument + '/dflux.png target="_blank"><IMG SRC=' + instrument + '/dflux.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<h3> <a name=dtrace></a> Dome flat trace position (2D Gaussian fitting). The legend gives fiber numbers. </h3>\n')
    html.write('<A HREF=' + instrument + '/dtrace.png target="_blank"><IMG SRC=' + instrument + '/dtrace.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<h3> <a name=dfwhm></a> Dome flat trace FWHM (2D Gaussian fitting). The legend gives fiber numbers. </h3>\n')
    html.write('<A HREF=' + instrument + '/dfwhm.png target="_blank"><IMG SRC=' + instrument + '/dfwhm.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    # FPI Plots ######################################################################################################################
    tmp01 = str("%.1f" % round(allcal['LINES'][fpi][0][0][0],1))
    tmp02 = str("%.1f" % round(allcal['LINES'][fpi][0][0][1],1))
    tmp03 = str("%.1f" % round(allcal['LINES'][fpi][0][0][2],1))
    tmp11 = str("%.1f" % round(allcal['LINES'][fpi][0][1][0],1))
    tmp12 = str("%.1f" % round(allcal['LINES'][fpi][0][1][1],1))
    tmp13 = str("%.1f" % round(allcal['LINES'][fpi][0][1][2],1))
    html.write('<H3> <a name=fpiflux></a>FPI line flux (1D). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpiflux0.png target="_blank"><IMG SRC=' + instrument + '/fpiflux0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpiflux1.png target="_blank"><IMG SRC=' + instrument + '/fpiflux1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=fpipos></a>FPI line position (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpipos0.png target="_blank"><IMG SRC=' + instrument + '/fpipos0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpipos1.png target="_blank"><IMG SRC=' + instrument + '/fpipos1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=fpifwhm></a>FPI line FWHM (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpifwhm0.png target="_blank"><IMG SRC=' + instrument + '/fpifwhm0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/fpifwhm1.png target="_blank"><IMG SRC=' + instrument + '/fpifwhm1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<HR>\n')

    # ThAr Plots ######################################################################################################################
    tmp01 = str("%.1f" % round(allcal['LINES'][thar][0][0][0],1))
    tmp02 = str("%.1f" % round(allcal['LINES'][thar][0][0][1],1))
    tmp03 = str("%.1f" % round(allcal['LINES'][thar][0][0][2],1))
    tmp11 = str("%.1f" % round(allcal['LINES'][thar][0][1][0],1))
    tmp12 = str("%.1f" % round(allcal['LINES'][thar][0][1][1],1))
    tmp13 = str("%.1f" % round(allcal['LINES'][thar][0][1][2],1))
    html.write('<H3> <a name=tflux></a>ThAr line flux per 10 reads (1D). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/tflux0.png target="_blank"><IMG SRC=' + instrument + '/tflux0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/tflux1.png target="_blank"><IMG SRC=' + instrument + '/tflux1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=tpos></a>ThAr lamp line position (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/tpos0.png target="_blank"><IMG SRC=' + instrument + '/tpos0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/tpos1.png target="_blank"><IMG SRC=' + instrument + '/tpos1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=tfwhm></a>ThAr lamp line FWHM (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/tfwhm0.png target="_blank"><IMG SRC=' + instrument + '/tfwhm0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/tfwhm1.png target="_blank"><IMG SRC=' + instrument + '/tfwhm1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<HR>\n')

    # UNe Plots ######################################################################################################################
    tmp01 = str("%.1f" % round(allcal['LINES'][une][0][0][0],1))
    tmp02 = str("%.1f" % round(allcal['LINES'][une][0][0][1],1))
    tmp03 = str("%.1f" % round(allcal['LINES'][une][0][0][2],1))
    tmp11 = str("%.1f" % round(allcal['LINES'][une][0][1][0],1))
    tmp12 = str("%.1f" % round(allcal['LINES'][une][0][1][1],1))
    tmp13 = str("%.1f" % round(allcal['LINES'][une][0][1][2],1))
    html.write('<H3> <a name=uflux></a>UNe line flux per 10 reads (1D). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/uflux0.png target="_blank"><IMG SRC=' + instrument + '/uflux0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/uflux1.png target="_blank"><IMG SRC=' + instrument + '/uflux1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=upos></a>UNe lamp line position (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/upos0.png target="_blank"><IMG SRC=' + instrument + '/upos0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/upos1.png target="_blank"><IMG SRC=' + instrument + '/upos1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    html.write('<H3> <a name=ufwhm></a>UNe lamp line FWHM (1D Gaussian fitting). The legends give fiber numbers. </H3>\n')
    html.write('<TABLE BORDER=2 CLASS="sortable">\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TH>pix0 = ['+tmp01+', '+tmp02+', '+tmp03+'] <TH>pix0 = ['+tmp11+', '+tmp12+', '+tmp13+']\n')
    html.write('<TR bgcolor=white>\n')
    html.write('<TD> <A HREF=' + instrument + '/ufwhm0.png target="_blank"><IMG SRC=' + instrument + '/ufwhm0.png WIDTH=700></A>\n')
    html.write('<TD> <A HREF=' + instrument + '/ufwhm1.png target="_blank"><IMG SRC=' + instrument + '/ufwhm1.png WIDTH=700></A>\n')
    html.write('</TABLE>\n')

    # Other Plots ####################################################################################################################
    html.write('<h3> <a name=sciobs></a> Science observation history </h3>\n')
    html.write('<A HREF=' + instrument + '/sciobs.png target="_blank"><IMG SRC=' + instrument + '/sciobs.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<H3> <a name=trace></a>Empirical PSF trace position, fiber 150, column 1000</H3>\n')
    html.write('<A HREF=' + instrument + '/trace.png target="_blank"><IMG SRC=' + instrument + '/trace.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<H3> <a name=detectors></a>Detectors</H3>\n')
    html.write('<P> (Note: the four colors indicate the four quadrants in each detector.) </P>\n')
    html.write('<H4> Dark Mean </h4>\n')
    html.write('<A HREF=' + instrument + '/biasmean.png target="_blank"><IMG SRC=' + instrument + '/biasmean.png WIDTH=750></A>\n')

    html.write('<H4> Dark Sigma </h4>\n')
    html.write('<A HREF=' + instrument + '/biassig.png target="_blank"><IMG SRC=' + instrument + '/biassig.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<H3> <a name=sky></a>Sky Brightness</H3>\n')
    html.write('<A HREF=' + instrument + '/moonsky.png target="_blank"><IMG SRC=' + instrument + '/moonsky.png WIDTH=750></A>\n')

    html.write('<H3> <a name=zero></a>Science frame zero point</H3>\n')
    html.write('<A HREF=' + instrument + '/zero.png target="_blank"><IMG SRC=' + instrument + '/zero.png WIDTH=750></A>\n')
    html.write('<HR>\n')

    html.write('<BR><BR><BR><BR>')
    html.write('</BODY></HTML>\n')

    html.close()

    ###############################################################################################
    # Lists of low throughput or broken fibers for each telescope
    badfibersPlate = np.array(['015','034','105','111','115','121','122','123','124','125','126','127',
                          '128','129','130','131','132','133','134','135','136','137','138','139',
                          '140','141','142','143','144','145','146','147','148','149','150','151',
                          '182','202','227','245','250','277','278','284','289'])
    deadfibersPlate = np.array(['211','273'])

    badfibersFPS = np.array([ '018','021','109','289'])
    deadfibersFPS = np.array(['025'])

    badfibersPlate_S = np.array(['031','034','039','061','067','069','083','084','091','129','136','140',
                           '145','147','151','165','180','241','269'])
    deadfibersPlate_S = None
    badfibersFPS_S = None
    deadfibersFPS_S = None

    if instrument == 'apogee-s':
        badfibersPlate = badfibersPlate_S
        deadfibersPlate = deadfibersPlate_S
        badfibersFPS = badfibersFPS_S
        deadfibersFPS = deadfibersFPS_S

    ###############################################################################################
    if exptable:
        # HTML for exposure info table
        exptit = instrument.upper() + ' Cal Exposure Info'
        exphtmlfile = specdir5 + 'monitor/' + instrument + '/expInfo_'+instrument+'.html'
        print("----> monitor:  Making " + os.path.basename(exphtmlfile))
        exphtml = open(exphtmlfile, 'w')
        exphtml.write('<HTML><HEAD><script src="../../../../sorttable.js"></script><title>' + exptit + '</title></head><BODY>\n')
        exphtml.write('<H1>' + exptit + '</H1>\n')
        exphtml.write('<HR>\n')
        exphtml.write('<TABLE BORDER=2 CLASS="sortable">\n')
        #                                         1       2       3      4         5          6          7         8       9          10        11         12        13         14         15
        headertext = '<TR bgcolor="#DCDCDC"> <TH>DATE <TH>MJD <TH># <TH>TYPE <TH>EXPTIME <TH>NREAD <TH>SHUTTER <TH>CONFIG <TH>DESIGN <TH>FIELD <TH>2D? <TH>1D? <TH>CFRAME? <TH>VISIT? <TH>2D MED FLUX\n'
        exphtml.write(headertext)
        g, = np.where((allexp['MJD'] >= startFPS) & (allexp['IMAGETYP'] != 'Object'))
        allexpG = allexp[g]
        umjd = np.unique(allexpG['MJD'])
        nmjd = len(umjd)
        for imjd in range(nmjd):
            print("----> monitor:   exptable for MJD " + str(umjd[imjd])+' ('+str(imjd+1)+'/'+str(nmjd)+')')
            g, = np.where(allexpG['MJD'] == umjd[imjd])
            if len(g) < 1: continue
            allexpi = allexpG[g]
            nexp = len(allexpi)
            if imjd > 0: exphtml.write(headertext)
            for iexp in range(nexp):
                num = allexpi['NUM'][iexp]
                smjd = str(umjd[imjd])
                bgcolor = '#f8f9f9'
                exptype = allexpi['IMAGETYP'][iexp]
                #if exptype == 'Dark': bgcolor = '#f6ddcc'
                if exptype == 'ArcLamp': bgcolor = '#fcf3cf'
                if exptype == 'QuartzFlat': bgcolor = '#d5f5e3'
                if exptype == 'DomeFlat': bgcolor = '#d6eaf8'
                if exptype == 'InternalFlat': bgcolor = '#e8daef'
                p1 = allexpi['DATEOBS'][iexp]
                p2 = smjd
                p3 = str(num)
                p4 = exptype
                p5 = ' '; p6 = ' '; p7 = ' '; p8 = ' '; p9 = ' '; p10 = ' '
                p11 = ' '; p12 = ' '; p13 = ' '; p14 = ' '; p15 = ' '
                twodfile = load.filename('2D',num=num,chip='b')
                if os.path.exists(twodfile):
                    flx = fits.getdata(twodfile)
                    hdr = fits.getheader(twodfile)
                    if hdr['OBSCMNT'][0:3] == 'FPI': 
                        exptype = 'FPI'
                        p4 = exptype
                        bgcolor = '#f8bbd0'
                    p5 = str(int(round(hdr['EXPTIME'])))
                    p6 = str(hdr['NREAD'])
                    try:
                        p7 = hdr['SHUTTER']
                        p8 = str(hdr['CONFIGID'])
                        p9 = str(hdr['DESIGNID'])
                        p10 = hdr['FIELDID']
                        p11 = 'yes'
                        if os.path.exists(twodfile.replace('2D','1D')): p12 = 'yes'
                        if hdr['CONFIGID'] != '':
                            cframe = load.filename('Cframe', plate=hdr['CONFIGID'], mjd=smjd, num=num, fps=True, chip='b')
                            if os.path.exists(cframe): p13 = 'yes'
                            visits = glob.glob(os.path.dirname(cframe)+'/'+prefix+'Visit-*fits')
                            if len(visits) > 1: p14 = 'yes'
                            if exptype == 'Dark': 
                                p15 = str(int(round(np.nanmedian(flx[:,900:1100])/hdr['NREAD'])))
                            else:
                                if exptype == 'DomeFlat' or exptype == 'QuartzFlat': 
                                    medim = np.nanmedian(flx[:,900:1100],axis=1)
                                    remedim = dln.rebin(medim,2048//8,tot=True) # rebin in spatial axis
                                    avgpeakflux = np.nanmean(remedim)
                                if exptype == 'ArcLamp':
                                    if allexpi['UNE'][iexp] == 1:
                                        sub = flx[:,1452-100:1452+100]
                                        thresh = 40
                                    if allexpi['THAR'][iexp] == 1:
                                        sub = flx[:,1566-100:1566+100]
                                        thresh = 1000
                                    smsub = medfilt2d(sub,(1,7))  # smooth in spectral axis
                                    resmsub = dln.rebin(smsub,(2048//8,200),tot=True) # rebin in spatial axis
                                    peakflux = np.nanmax(resmsub,axis=1)  # peak flux feature in spectral dim.
                                    avgpeakflux = np.nanmean(peakflux)
                                if exptype == 'FPI':
                                    sub = flx[:,900:1100]
                                    smsub = medfilt2d(sub,(1,7))  # smooth in spectral axis
                                    resmsub = dln.rebin(smsub,(2048//8,200),tot=True) # rebin in spatial axis
                                    peakflux = np.nanmax(resmsub,axis=1)  # peak flux feature in spectral dim.
                                    avgpeakflux = np.nanmean(peakflux)
                                p15 = str(int(round(avgpeakflux/hdr['NREAD'])))
                    except: continue

                out1 = '<TR bgcolor="'+bgcolor+'"><TD>'+p1+'<TD>'+p2+'<TD>'+p3+'<TD>'+p4+'<TD>'+p5+'<TD>'
                out2 = p6+'<TD>'+p7+'<TD>'+p8+'<TD>'+p9+'<TD>'+p10+'<TD align=center>'+p11+'<TD align=center>'+p12
                out3 = '<TD align=center>'+p13+'<TD align=center>'+p14+'<TD align=right>'+p15+'\n'
                exphtml.write(out1+out2+out3)
        exphtml.write('</TABLE></BODY></HTML>\n')
        exphtml.close()

    ###############################################################################################
    # HTML for individual fiber throughput plots (dome flats)

    fibdir = specdir5 + 'monitor/' + instrument + '/fiber/'
    if os.path.exists(fibdir) is False: os.mkdir(fibdir)
    fhtml = open(fibdir + 'fiber.html', 'w')
    fhtml.write('<HTML><HEAD><script src="../../../../sorttable.js"></script><title>' + tit + '</title></head><BODY>\n')
    fhtml.write('<H1>' + tit + '</H1>\n')
    fhtml.write('<HR>\n')
    fhtml.write('<P> The throughput plots show the median dome flat flux in each fiber divided by the maximum ')
    fhtml.write('across all fibers in a given observation.</P>\n')
    fhtml.write('<P><FONT color="#E53935">Red</FONT> highlighting indicates broken fibers.</P>\n')
    fhtml.write('<P><FONT color="#FFA726">Orange</FONT> highlighting indicates fibers with long-term throughput deviations.</P>\n')
    fhtml.write('<TABLE BORDER=2 CLASS="sortable">\n')
    fhtml.write('<TR bgcolor="#DCDCDC"> <TH>Fiber<BR>(MTP #) <TH>Fiber<BR>"Goodness" <TH>Median Dome Flat Flux <TH>Throughput\n')
    for ifiber in range(300):
        cfib = str(ifiber+1).zfill(3)
        cblock = str(np.ceil((ifiber+1)/30).astype(int))
        plotfile1 = 'fiber' + cfib + '.png'
        plotfile2 = 'fiber' + cfib + '_throughput.png'

        fibqual = 'normal'
        bgcolor = '#FFFFFF'

        if deadfibersPlate is not None:
            bd, = np.where(cfib == deadfibersPlate)
            if len(bd) >= 1: fibqual = 'previously broken<BR>fixed 4 FPS'
        if badfibersPlate is not None:
            bd, = np.where(cfib == badfibersPlate)
            if len(bd) >= 1: fibqual = 'previously low flux<BR>fixed 4 FPS'
        if deadfibersFPS is not None:
            bd, = np.where(cfib == deadfibersFPS)
            if len(bd) >= 1: 
                fibqual = 'dead/broken'
                bgcolor = 'red'
        if badfibersFPS is not None:
            bd, = np.where(cfib == badfibersFPS)
            if len(bd) >= 1: 
                fibqual = 'low flux'
                bgcolor = 'yellow'

        fhtml.write('<TR bgcolor="' + bgcolor + '">')
        fhtml.write('<TD ALIGN=center>' + cfib + '<BR>(' + cblock + ') <TD ALIGN=center>' + fibqual)
        fhtml.write('<TD> <A HREF=' + plotfile1 + ' target="_blank"><IMG SRC=' + plotfile1 + ' WIDTH=700></A>')
        fhtml.write('<TD ALIGN=center><A HREF=' + plotfile2 + ' target="_blank"><IMG SRC=' + plotfile2 + ' WIDTH=700></A>\n')
    fhtml.write('</TABLE></BODY></HTML>\n')
    fhtml.close()

    ###############################################################################################
    # HTML for individual fiber throughput plots (quartz lamp)
    fibdir = specdir5 + 'monitor/' + instrument + '/fiber/'
    if os.path.exists(fibdir) is False: os.mkdir(fibdir)
    fhtml = open(fibdir + 'fiber_qrtz.html', 'w')
    tit = instrument.upper()+' Fiber Throughput (Quartz)'
    fhtml.write('<HTML><HEAD><script src="../../../../sorttable.js"></script><title>' + tit + '</title></head><BODY>\n')
    fhtml.write('<H1>' + tit + '</H1>\n')
    fhtml.write('<HR>\n')
    fhtml.write('<P> The throughput plots show the quartz lamp flux in each fiber divided by the maximum ')
    fhtml.write('across all fibers in a given observation.</P>\n')
    fhtml.write('<TABLE BORDER=2 CLASS="sortable">\n')
    fhtml.write('<TR bgcolor="#DCDCDC"> <TH>Fiber<BR>(MTP #) <TH>Quartz Flux <TH>Throughput\n')
    for ifiber in range(300):
        cfib = str(ifiber+1).zfill(3)
        cblock = str(np.ceil((ifiber+1)/30).astype(int))
        plotfile1 = 'fiber' + cfib + '_qrtz.png'
        plotfile2 = 'fiber' + cfib + '_throughput_qrtz.png'

        fhtml.write('<TR>')
        fhtml.write('<TD ALIGN=center>' + cfib + '<BR>(' + cblock + ')')
        fhtml.write('<TD> <A HREF=' + plotfile1 + ' target="_blank"><IMG SRC=' + plotfile1 + ' WIDTH=700></A>')
        fhtml.write('<TD ALIGN=center><A HREF=' + plotfile2 + ' target="_blank"><IMG SRC=' + plotfile2 + ' WIDTH=700></A>\n')
    fhtml.write('</TABLE></BODY></HTML>\n')
    fhtml.close()

    ###############################################################################################
    # HTML for flat field relative flux plots
#    fhtml = open(specdir5 + 'monitor/' + instrument + '/flatflux.html', 'w')
#    tit = 'APOGEE-N Flat Field Relative Flux plots'
#    if instrument != 'apogee-n': tit = 'APOGEE-S Flat Field Relative Flux plots'
#    fhtml.write('<HTML><HEAD><script src="../../../sorttable.js"></script><title>' + tit + '</title></head><BODY>\n')
#    fhtml.write('<H1>' + tit + '</H1>\n')
#    fhtml.write('<TABLE BORDER=2  CLASS="sortable">\n')
#    fhtml.write('<TR bgcolor="#DCDCDC"> <TH>MJD <TH>DATE <TH>FIELD <TH>PLATE <TH>GREEN CHIP PLOT\n')
#    pfiles0 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/585*/plots/apFlux-b-*jpg'))
#    pfiles1 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/586*/plots/apFlux-b-*jpg'))
#    pfiles2 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/587*/plots/apFlux-b-*jpg'))
#    pfiles3 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/588*/plots/apFlux-b-*jpg'))
#    pfiles4 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/589*/plots/apFlux-b-*jpg'))
#    pfiles5 = np.array(glob.glob(specdir4 + 'visit/' + telescope + '/*/*/584*/plots/apFlux-b-*jpg'))
#    pfiles = np.concatenate([pfiles0, pfiles1, pfiles2, pfiles3, pfiles4, pfiles5])
#    for i in range(len(pfiles)):
#        tmp = pfiles[i].split(telescope + '/')[1].split('/')
#        gfield = tmp[0]
#        gplate = tmp[1]
#        gmjd = tmp[2]
#        t = Time(float(gmjd), format='mjd')
#        gdate = t.fits
#        gplot = tmp[-1]
#        relpath = 'flatflux/' + gplot
#        fhtml.write('<TR>')
#        fhtml.write('<TD ALIGN=center>' + gmjd + '<TD>' + gdate + '<TD>' + gfield + '<TD>' + gplate + '<TD> <A HREF=' + relpath + ' target="_blank"><IMG SRC=' + relpath + ' WIDTH=300></A>')
#    fhtml.write('</TABLE></BODY></HTML>\n')
#    fhtml.close()

#    for i in range(len(pfiles)):
#        gplot = pfiles[i].split(telescope + '/')[1].split('/')[-1]
#        check = glob.glob('flatflux/' + gplot)
#        if len(check) < 1: subprocess.call(['scp', pfiles[i], sdir5 + 'flatflux/'])


    tmp = allcal[qrtz]
    caljd = tmp['JD'] - 2.4e6
    t = Time(tmp['JD'], format='jd')
    years = np.unique(np.floor(t.byear)) + 1
    if instrument == 'apogee-n': year = years[1:]
    cyears = years.astype(int).astype(str)
    nyears = len(years)
    t = Time(years, format='byear')
    yearjd = t.jd - 2.4e6
    minjd = np.min(caljd)
    maxjd = np.max(caljd)
    jdspan = maxjd - minjd
    xmin = minjd - jdspan * 0.01
    xmax = maxjd + jdspan * 0.055
    xspan = xmax-xmin

    if makedomeplots is True:
        ###########################################################################################
        # Individual fiber throughput plots

        for i in range(300):
            gdcal = allexp[dome]
            caljd = gdcal['JD'] - 2.4e6
            ymax1 = 27;   ymin1 = 0 - ymax1 * 0.05;   yspan1 = ymax1 - ymin1
            ymax2 = 1.1; ymin2 = 0;                  yspan2 = ymax2 - ymin2

            plotfile = specdir5 + 'monitor/' + instrument + '/fiber/fiber' + str(i + 1).zfill(3) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(28,7.5))
                ax = plt.subplot2grid((1,1), (0,0))
                ax.set_xlim(xmin, xmax - xspan*0.05)
                ax.set_ylim(ymin1, ymax1)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                ax.text(-0.03, 0.5, r'Median Flux / 1,000', rotation=90, ha='right', va='center', transform=ax.transAxes)
                ax.axvline(x=59146, color='r', linewidth=2)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    ax.text(yearjd[iyear], ymax1+yspan1*0.02, cyears[iyear], ha='center')

                yvals = np.empty((len(caljd), nchips))
                for ichip in range(nchips):
                    yvals[:, ichip] = gdcal['MED'][:, ichip, 299-i] / 1000
                    ax.scatter(caljd, yvals[:, ichip], marker='o', s=markersz, c=colors2[ichip], alpha=alf)
                    ax.text(0.995, 0.75-(0.25*ichip), chips[ichip].capitalize()+'\n'+'Chip', c=colors2[ichip], 
                            fontsize=fsz, va='center', ha='right', transform=ax.transAxes, bbox=bboxpar)
                            
                # Bin up the data points and plot black squares
                meanyvals = np.nanmean(yvals, axis=1)
                tmin = np.min(caljd)
                tmax = np.max(caljd) + fiberdaysbin
                xx = np.arange(tmin, tmax, fiberdaysbin)
                nbins = len(xx)
                binx = []
                biny = []
                for k in range(nbins-1):
                    gd, = np.where((caljd >= xx[k]) & (caljd < xx[k+1]))
                    if len(gd) > 0:
                        binx.append(np.nanmean([xx[k], xx[k+1]]))
                        biny.append(np.nanmean(meanyvals[gd]))
                ax.scatter(binx, biny, marker='D', s=markersz*5, color='k', zorder=10)

                fig.subplots_adjust(left=0.045,right=0.99,bottom=0.115,top=0.94,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

            plotfile = specdir5 + 'monitor/' + instrument + '/fiber/fiber' + str(i + 1).zfill(3) + '_throughput.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(28,7.5))
                ax = plt.subplot2grid((1,1), (0,0))
                ax.set_xlim(xmin, xmax - xspan*0.05)
                ax.set_ylim(ymin2, ymax2)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                ax.text(-0.03, 0.5, r'Flux / max(Flux)', rotation=90, ha='right', va='center', transform=ax.transAxes)
                ax.axvline(x=59146, color='r', linewidth=2)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    ax.text(yearjd[iyear], ymax2+yspan2*0.02, cyears[iyear], ha='center')

                yvals = np.empty((len(caljd), nchips))
                for ichip in range(nchips):
                    yvals[:, ichip] = gdcal['MED'][:, ichip, 299-i] / np.nanmax(gdcal['MED'][:, ichip, :], axis=1)
                    ax.scatter(caljd, yvals[:, ichip], marker='o', s=markersz, c=colors2[ichip], alpha=alf)
                    ax.text(0.995, 0.75-(0.25*ichip), chips[ichip].capitalize()+'\n'+'Chip', c=colors2[ichip], 
                            fontsize=fsz, va='center', ha='right', transform=ax.transAxes, bbox=bboxpar)

                # Bin up the data points and plot black squares
                meanyvals = np.nanmean(yvals, axis=1)
                tmin = np.min(caljd)
                tmax = np.max(caljd) + fiberdaysbin
                xx = np.arange(tmin, tmax, fiberdaysbin)
                nbins = len(xx)
                binx = []
                biny = []
                for k in range(nbins-1):
                    gd, = np.where((caljd >= xx[k]) & (caljd < xx[k+1]))
                    if len(gd) > 0:
                        binx.append(np.nanmean([xx[k], xx[k+1]]))
                        biny.append(np.nanmean(meanyvals[gd]))
                ax.scatter(binx, biny, marker='D', s=markersz*5, color='k', zorder=10)

                fig.subplots_adjust(left=0.045,right=0.99,bottom=0.115,top=0.94,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

    if makequartzplots is True:
        for i in range(300):
            gd, = np.where(allcal['QRTZ'] > 0)
            gdcal = allcal[gd]
            caljd = gdcal['JD'] - 2.4e6
            ymax1 = 50;   ymin1 = 0 - ymax1 * 0.05;   yspan1 = ymax1 - ymin1
            #ymax2 = 1.1; ymin2 = 0;                  yspan2 = ymax2 - ymin2

            plotfile = specdir5 + 'monitor/' + instrument + '/fiber/fiber' + str(i + 1).zfill(3) + '_qrtz.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(28,7.5))
                ax = plt.subplot2grid((1,1), (0,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin1, ymax1)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                ax.text(-0.03, 0.5, r'Flux / 1,000', rotation=90, ha='right', va='center', transform=ax.transAxes)
                ax.axvline(x=59146, color='r', linewidth=2)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    ax.text(yearjd[iyear], ymax1+yspan1*0.02, cyears[iyear], ha='center')

                for ichip in range(nchips):
                    yvals = gdcal['FLUX'][:, ichip, 299-i] / 1000
                    ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors2[ichip], alpha=alf)
                    ax.text(0.995, 0.75-(0.25*ichip), chips[ichip].capitalize()+'\n'+'Chip', c=colors2[ichip], 
                            fontsize=fsz, va='center', ha='right', transform=ax.transAxes, bbox=bboxpar)

                fig.subplots_adjust(left=0.045,right=0.99,bottom=0.115,top=0.94,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

            plotfile = specdir5 + 'monitor/' + instrument + '/fiber/fiber' + str(i + 1).zfill(3) + '_throughput_qrtz.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(28,7.5))
                ax = plt.subplot2grid((1,1), (0,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin2, ymax2)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                ax.text(-0.03, 0.5, r'Flux / max(Flux)', rotation=90, ha='right', va='center', transform=ax.transAxes)
                ax.axvline(x=59146, color='r', linewidth=2)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    ax.text(yearjd[iyear], ymax2+yspan2*0.02, cyears[iyear], ha='center')

                for ichip in range(nchips):
                    yvals = gdcal['FLUX'][:, ichip, 299-i] / np.nanmax(gdcal['FLUX'][:, ichip, :], axis=1)
                    ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors2[ichip], alpha=alf)
                    ax.text(0.995, 0.75-(0.25*ichip), chips[ichip].capitalize()+'\n'+'Chip', c=colors2[ichip], 
                            fontsize=fsz, va='center', ha='right', transform=ax.transAxes, bbox=bboxpar)

                fig.subplots_adjust(left=0.045,right=0.99,bottom=0.115,top=0.94,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

    if makeplots is True:
        ###########################################################################################
        # snhistory.png
        plotfile = specdir5 + 'monitor/' + instrument + '/snhistory.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            snbins = [9,10]
            magmin = '10.6'
            magmax = '11.0'

            plateobs, = np.where(allsnr['MJD'] < startFPS)
            allsnrplate = allsnr[plateobs]
            part1, = np.where(allsnr['MJD'] > startFPS)
            fpsfield = np.array(allsnr['FIELD'][part1]).astype(int)
            if instrument == 'apogee-n':
                part2, = np.where((fpsfield > 100000) & (fpsfield < 110000))
                allsnrfps = allsnr[part1][part2]
            else: allsnrfps = allsnr[part1]
            allsnrg = vstack([Table(allsnrplate), Table(allsnrfps)])
            g, = np.where(np.nanmedian(allsnrg['NSNBINS'][:,snbins[0]:snbins[1]], axis=1) > 5)
            allsnrg = allsnrg[g]


            #medsnrG = np.nanmedian(allsnr['ESNBINS'][:,snbins[0]:snbins[1],1], axis=1)
            #medesnrG = np.nanstd(allsnr['ESNBINS'][:,snbins[0]:snbins[1],1], axis=1)
            #sigsnrG = np.nanstd(medsnrG)
            #limesnrG = medsnrG + 2*medesnrG
            #pdb.set_trace()
            #gd, = np.where((allsnrgd['NSNBINS'][:, snbins[0]:snbins[1]] > 5) & (allsnr['SNBINS'][:, snbins[0]:snbins[1], 1] > 0) & (allsnr['ESNBINS'][:, snbins[0]:snbins[1], 1] < limesnrG))
            #allsnrg = allsnr[gd]
            ngd = len(allsnrg)

            ymin = -0.5
            ymax = 30
            yspan = ymax-ymin

            fig = plt.figure(figsize=(37,20))

            for ichip in range(nchips):
                chip = chips[ichip]
                ax = plt.subplot2grid((nchips,1), (ichip,0))
                ax.set_xlim(xmin, xmax)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                if ichip == 1: ax.text(-0.035, 0.5, r'S/N$^{2}$ per minute ($' + magmin + r' < H < ' + magmax + r'$)', transform=ax.transAxes, rotation=90, ha='right', va='center')
                if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                ax.axvline(x=59146, color='teal', linewidth=2)
                ax.axvline(x=startFPS, color='teal', linewidth=2)
                ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                xvals = allsnrg['JD']
                yvals = np.nanmedian(allsnrg['MEDSNBINS'][:, snbins[0]:snbins[1], 2-ichip], axis=1) / np.sqrt((allsnrg['EXPTIME'] / 60))
                yvals = np.nanmedian(allsnrg['MEDSNBINS'][:, snbins[0]:snbins[1], 2-ichip], axis=1)**2 / (allsnrg['EXPTIME'] / 60)
                g, = np.where(yvals > 0)
                xvals = xvals[g]
                yvals = yvals[g]
                scolors = allsnrg['MOONPHASE'][g]

                if telescope != 'lco25m':
                    plate, = np.where(xvals < startFPS)
                    fpsi, = np.where(xvals > startFPS)
                    print('  snbins = ' + str(snbins[0]) + ':' + str(snbins[1]))
                    print('  S/N Plate (' + chip + '):  ' + str("%.3f" % round(np.nanmedian(yvals[plate]),3)))
                    if len(fpsi) > 0: print('  S/N FPS (' + chip + '):  ' + str("%.3f" % round(np.nanmedian(yvals[fpsi]),3)))
                    if len(fpsi) > 0: print('  Ratio (' + chip + '): ' + str("%.3f" % round(np.nanmedian(yvals[fpsi]) / np.nanmedian(yvals[plate]),3)))

                    xx = [np.min(xvals[plate]),np.max(xvals[plate])]
                    yy = [np.nanmedian(yvals[plate]), np.nanmedian(yvals[plate])]
                    pl1 = ax.plot(xx, yy, c='r', linewidth=4, label='plate median ('+str(int(round(np.nanmedian(yvals[plate]))))+')')

                    if len(fpsi) > 0: 
                        xx = [np.min(xvals[fpsi]),np.max(xvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        pl2 = ax.plot(xx, yy, c='b', linewidth=4, label='FPS median ('+str(int(round(np.nanmedian(yvals[fpsi]))))+')')

                    ax.legend(loc=[0.25,0.78], ncol=2, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)
                else:
                    plate1, = np.where(xvals < 59000)
                    plate2, = np.where((xvals > 59000) & (xvals < 59500))
                    fpsi, = np.where(xvals > startFPS)
                    #print('  snbins = ' + str(snbins[0]) + ':' + str(snbins[1]))
                    #print('  S/N Plate (' + chip + '):  ' + str("%.3f" % round(np.nanmedian(yvals[plate]),3)))
                    #if len(fpsi) > 0: print('  S/N FPS (' + chip + '):  ' + str("%.3f" % round(np.nanmedian(yvals[fpsi]),3)))
                    #if len(fpsi) > 0: print('  Ratio (' + chip + '): ' + str("%.3f" % round(np.nanmedian(yvals[fpsi]) / np.nanmedian(yvals[plate]),3)))

                    xx = [np.min(xvals[plate1]),np.max(xvals[plate1])]
                    yy = [np.nanmedian(yvals[plate1]), np.nanmedian(yvals[plate1])]
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, label='plate1 median ('+str(int(round(np.nanmedian(yvals[plate1]))))+')')
                    xx = [np.min(xvals[plate2]),np.max(xvals[plate2])]
                    yy = [np.nanmedian(yvals[plate2]), np.nanmedian(yvals[plate2])]
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(1,1)), label='plate2 median ('+str(int(round(np.nanmedian(yvals[plate2]))))+')')

                    if len(fpsi) > 0: 
                        xx = [np.min(xvals[fpsi]),np.max(xvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        pl2 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(5,1)), label='FPS median ('+str(int(round(np.nanmedian(yvals[fpsi]))))+')')

                    ax.legend(loc=[0.65,0.1], ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)

                sc1 = ax.scatter(xvals, yvals, marker='o', s=markersz, c=scolors, cmap='copper')#, c=colors[ifib], alpha=alf)#, label='Fiber ' + str(fibers[ifib]))
                ylims = ax.get_ylim()
                ymin = ylims[0]
                ymax = ylims[1]
                yspan = ymax - ymin
                ymax = ymax+yspan*0.10
                yspan = ymax - ymin
                ax.set_ylim(ymin, ymax)

                if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                if instrument == 'apogee-n' and ichip == 0: 
                    ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                ax_divider = make_axes_locatable(ax)
                cax = ax_divider.append_axes("right", size="2%", pad="1%")
                cb1 = colorbar(sc1, cax=cax, orientation="vertical")
                cax.minorticks_on()
                cax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
                cax.tick_params(axis='both',which='major',length=axmajlen)
                cax.tick_params(axis='both',which='minor',length=axminlen)
                cax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
                if ichip == 1: ax.text(1.065, 0.5, r'Moon Phase',ha='left', va='center', rotation=-90, transform=ax.transAxes)

            fig.subplots_adjust(left=0.052,right=0.951,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # qflux.png
        plotfile = specdir5 + 'monitor/' + instrument + '/qflux.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,20))
            ymax = 70000
            if instrument == 'apogee-s': 
                ymax = 125000
            ymin = 0 - ymax * 0.05
            yspan = ymax - ymin

            gdcal = allcal[qrtz]
            caljd = gdcal['JD'] - 2.4e6

            for ichip in range(nchips):
                chip = chips[ichip]

                ax = plt.subplot2grid((nchips,1), (ichip,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.yaxis.set_major_locator(ticker.MultipleLocator(20000))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                if ichip == 1: ax.set_ylabel(r'Median Flux', labelpad=12)
                if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                ax.axvline(x=59146, color='teal', linewidth=2)
                ax.axvline(x=startFPS, color='teal', linewidth=2)
                if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                if instrument == 'apogee-n' and ichip == 0:
                    ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                ax.text(0.02,0.05,chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                for ifib in range(nplotfibs):
                    yvals = gdcal['FLUX'][:, ichip, fibers[ifib]]  / gdcal['NREAD']*10.0
                    ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                if ichip == 0: 
                    ax.legend(loc=[0.2,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # qtrace.png
        # Time series plot of median dome flat flux from cross sections across fibers
        if os.path.exists(qtracefile):
            plotfile = specdir5 + 'monitor/' + instrument + '/qtrace.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                #gfibers = np.array([20, 70, 120, 170, 220, 270])[::-1]
                #gcolors = np.array(['midnightblue', 'deepskyblue', 'mediumorchid', 'red', 'orange', 'magenta', 'darkgreen', 'limegreen', 'maroon'])[::-1]
                #gfibers = np.array([0, 49, 99, 149, 199, 249, 299])[::-1]
                #ngplotfibs = len(gfibers)

                fig = plt.figure(figsize=(35,20))
                ymax = 2.5
                ymin = -2.5
                yspan = ymax - ymin
                dtrace = fits.getdata(specdir5 + 'monitor/' + instrument + 'QuartzFlatTrace-all.fits')
                gd, = np.where((dtrace['MJD'] > 50000) & (dtrace['GAUSS_NPEAKS'][:,1] > 295))
                gdtrace = dtrace[gd]
                gcent = gdtrace['GAUSS_CENT'][:,:,fibers]
                xvals = gdtrace['MJD']

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    #ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Quartz Trace Residuals (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    #ax.axhline(y=0, color='k', linestyle='dashed', alpha=alf)
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02,0.05,chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        medcent = np.nanmedian(gcent[:, ichip, ifib])
                        yvals = gcent[:, ichip, ifib] - medcent
                        ax.scatter(xvals, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # qtrace2.png
        if os.path.exists(qtracefile):
            plotfile = specdir5 + 'monitor/' + instrument + '/qtrace2.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))
                ymax = 1010
                ymin = 1038
                yspan = ymax - ymin

                fibs = np.arange(148,153)
                nfibs = len(fibs)

                gd, = np.where(qtrace['MJD'] > 50000)
                qtz = qtrace[gd]
                qpos = qtz['GAUSS_CENT']
                eqpos = qtz['E_GAUSS_CENT']
                qmjd = qtz['MJD']

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Trace Position (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n': ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.006, 0.96, chip.capitalize() + '\n' + 'Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nfibs):
                        yvals = qpos[:, ichip, fibs[ifib]]
                        ax.scatter(qmjd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibs[ifib]))

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.07,right=0.99,bottom=0.06,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # qfwhm.png
        if os.path.exists(qtracefile):
            plotfile = specdir5 + 'monitor/' + instrument + '/qfwhm.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))
                ymax = 3.0
                if instrument == 'apogee-s': 
                    ymax = 3.0
                ymin = 0.8
                yspan = ymax - ymin

                gd, = np.where(qtrace['MJD'] > 50000)
                qtz = qtrace[gd]
                qmjd = qtz['MJD']
                qfwhm = qtz['GAUSS_SIGMA']*2.355

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'FWHM (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.05, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        yvals = qfwhm[:, ichip, ifib]
                        ax.scatter(qmjd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # dflux.png
        plotfile = specdir5 + 'monitor/' + instrument + '/dflux.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,20))
            ymax = 30000
            if instrument == 'apogee-s': ymax = 20000
            ymin = 0 - ymax*0.05
            yspan = ymax - ymin

            gdcal = allexp[dome]
            caljd = gdcal['JD'] - 2.4e6

            for ichip in range(nchips):
                chip = chips[ichip]

                ax = plt.subplot2grid((nchips,1), (ichip,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                if ichip == 1: ax.set_ylabel(r'Median Flux', labelpad=12)
                if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                ax.axvline(x=59146, color='teal', linewidth=2)
                ax.axvline(x=startFPS, color='teal', linewidth=2)
                if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                if instrument == 'apogee-n' and ichip == 0:
                    ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                w = np.nanmedian(gdcal['MED'][:, ichip, :])
                #ax.axhline(y=w, color='k', linewidth=3, zorder=1)

                for ifib in range(nplotfibs):
                    yvals = gdcal['MED'][:, ichip, fibers[ifib]]
                    ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                if ichip == 0: 
                    ax.legend(loc=[0.24,0.80], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # dtrace.png
        # Time series plot of dome flat trace positions
        if os.path.exists(dtracefile):
            plotfile = specdir5 + 'monitor/' + instrument + '/dtrace.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                #gfibers = np.array([20, 70, 120, 170, 220, 270])[::-1]
                #gcolors = np.array(['midnightblue', 'deepskyblue', 'mediumorchid', 'red', 'orange', 'magenta', 'darkgreen', 'limegreen', 'maroon'])[::-1]
                #gfibers = np.array([0, 49, 99, 149, 199, 249, 299])[::-1]
                #ngplotfibs = len(gfibers)

                fig = plt.figure(figsize=(35,20))
                ymax = 2.5
                ymin = -2.5
                yspan = ymax - ymin
                dtrace = fits.getdata(specdir5 + 'monitor/' + instrument + 'DomeFlatTrace-all.fits')
                gd, = np.where((dtrace['MJD'] > 50000) & (dtrace['GAUSS_NPEAKS'][:,1] > 295))
                gdtrace = dtrace[gd]
                gcent = gdtrace['GAUSS_CENT'][:,:,fibers]
                xvals = gdtrace['MJD']

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    #ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Dome Flat Trace Residuals (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    ax.axhline(y=0, color='k', linestyle='dashed', alpha=alf)
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        medcent = np.nanmedian(gcent[:, ichip, ifib])
                        yvals = gcent[:, ichip, ifib] - medcent
                        ax.scatter(xvals, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc=[0.2,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # dfwhm.png
        if os.path.exists(dtracefile):
            plotfile = specdir5 + 'monitor/' + instrument + '/dfwhm.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))
                ymax = 3
                if instrument == 'apogee-s': 
                    ymax = 3
                ymin = 0.8
                yspan = ymax - ymin

                gd, = np.where(dtrace['MJD'] > 50000)
                df = dtrace[gd]
                dmjd = df['MJD']
                dfwhm = df['GAUSS_SIGMA']*2.355

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'FWHM (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        yvals = dfwhm[:, ichip, ifib]
                        ax.scatter(dmjd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                if ichip == 0: 
                    ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # fpiflux.png
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/fpiflux' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(24,20))

                gdcal = allcal[fpi]
                caljd = gdcal['JD'] - 2.4e6

                mnjd = np.nanmin(caljd)
                mxjd = np.nanmax(caljd)
                jdspan = mxjd-mnjd
                xmin0 = mnjd-jdspan*0.04
                xmax0 = mxjd+jdspan*0.1
                xspan0 = xmax0-xmin0

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin0, xmax0)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
                    #ax.yaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Median Flux', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 0])
                    ymin = 0
                    ymax = w * 1.9
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    medfluxfib = np.zeros(nplotfibs)
                    for ifib in range(nplotfibs):
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 0]
                        ax.scatter(caljd, yvals, marker='o', s=8, c=colors[ifib], label=str(fibers[ifib]))

                    ax.text(0.02,0.05,chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    if ichip == 0: 
                        ax.legend(loc='lower center', ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=4, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.092,right=0.985,bottom=0.071,top=0.960,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # fpipos.png
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/fpipos' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(24,20))

                gdcal = allcal[fpi]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin0, xmax0)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Position (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 1])
                    #sig = np.nanstd(gdcal['GAUSS'][:, iline, ichip, :, 1])
                    ymin = w - 10
                    ymax = w + 10
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz, color='teal', va='top', ha='right', bbox=bboxpar)
                    #if instrument == 'apogee-n': ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz, color='teal', va='top', ha='center', bbox=bboxpar)
                    #ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz, color='teal', va='top', ha='left', bbox=bboxpar)
                    #ax.text(0.006, 0.96, chip.capitalize() + '\n' + 'Chip', transform=ax.transAxes, fontsize=fsz, ha='left', va='top', color=chip, bbox=bboxpar)

                    ax.text(0.02,0.05,chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 1] 
                        ax.scatter(caljd, yvals, marker='o', s=8, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc='lower center', ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=4, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.092,right=0.985,bottom=0.071,top=0.960,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # fpifwhm.png
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/fpifwhm' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(24,20))

                gdcal = allcal[fpi]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin0, xmax0)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'FWHM (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 2])*2.355
                    ymin = w * 0.5
                    ymax = w * 1.5
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz, color='teal', va='top', ha='right', bbox=bboxpar)
                    #if instrument == 'apogee-n': ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz, color='teal', va='top', ha='center', bbox=bboxpar)
                    #ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz, color='teal', va='top', ha='left', bbox=bboxpar)
                    #ax.text(0.006, 0.96, chip.capitalize() + '\n' + 'Chip', transform=ax.transAxes, fontsize=fsz, ha='left', va='top', color=chip, bbox=bboxpar)

                    ax.text(0.02,0.05,chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='bottom', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 2] * 2.355
                        ax.scatter(caljd, yvals, marker='o', s=8, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc='lower center', ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=4, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.092,right=0.985,bottom=0.071,top=0.960,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # tharflux.png
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/tflux' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))
                #ymax = np.array([510000, 58000, 16000]) 
                #if instrument == 'apogee-s': ymax = np.array([110000, 30000, 3000])
                #ymin = 0 - ymax * 0.05
                #yspan = ymax - ymin

                gdcal = allcal[thar]
                caljd = gdcal['JD']-2.4e6
                #flux = gdcal['GAUSS'][:,:,:,:,0] * gdcal['GAUSS'][:,:,:,:,2]**2
                #flux = gdcal['GAUSS'][:,:,:,:,0] * gdcal['GAUSS'][:,:,:,:,2]**2

                for ichip in range(nchips):
                    chip = chips[ichip]
                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    #ax.set_ylim(ymin[ichip], ymax[ichip])
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Line Flux', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 0])
                    ymin = 0
                    ymax = w * 2.5
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0:
                            ylims = ax.get_ylim()
                            ax.text(yearjd[iyear], ylims[1]+((ylims[1]-ylims[0])*0.025), cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        #pdb.set_trace()
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 0] / gdcal['NREAD']*10.0
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]))

                    if ichip == 0: 
                        ax.legend(loc='lower center', ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # ThArNe lamp line position
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/tpos' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))

                gdcal = allcal[thar]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]
                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Position (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 1])
                    ymin = w * 0.94
                    ymax = w * 1.06
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        #w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 1])
                        #ax.axhline(y=w, color=colors[ifib], linewidth=2, zorder=2)
                        #ax.axhline(y=w, color='k', linewidth=3, zorder=1)
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 1]
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # ThArNe lamp line FWHM
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/tfwhm' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))

                gdcal = allcal[thar]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'FWHM ($\rm \AA$)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, :, 2])
                    ymin = w * 0.5
                    ymax = w * 1.5
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        #w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 2])
                        #ax.axhline(y=w, color=colors[ifib], linewidth=2, zorder=2)
                        #ax.axhline(y=w, color='k', linewidth=3, zorder=1)
                        yvals = 2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 2]
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # uneflux.png
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/uflux' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))
                ymax = np.array([45000, 3000, 12000])
                if instrument == 'apogee-s': ymax = np.array([6000, 1500, 3000])
                ymin = 0 - ymax*0.05
                yspan = ymax - ymin

                gdcal = allcal[une]
                caljd = gdcal['JD'] - 2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    #ax.set_ylim(ymin[ichip], ymax[ichip])
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Line Flux', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)

                    w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, :, 0])
                    ymin = 0
                    ymax = w * 2.5
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + '\n' + 'Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0:
                            ylims = ax.get_ylim()
                            ax.text(yearjd[iyear], ylims[1]+((ylims[1]-ylims[0])*0.025), cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        #w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 2])
                        #ax.axhline(y=w, color=colors[ifib], linewidth=2, zorder=2)
                        #ax.axhline(y=w, color='k', linewidth=3, zorder=1)
                        yvals = 2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 0]
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # UNe lamp line position
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/upos' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))

                gdcal = allcal[une]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'Position (pix)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(gdcal['GAUSS'][:, iline, ichip, :, 1])
                    ymin = w * 0.94
                    ymax = w * 1.06
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        #w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 1])
                        #ax.axhline(y=w, color=colors[ifib], linewidth=2, zorder=2)
                        #ax.axhline(y=w, color='k', linewidth=3, zorder=1)
                        yvals = gdcal['GAUSS'][:, iline, ichip, ifib, 1]
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # UNe lamp line FWHM
        for iline in range(2):
            plotfile = specdir5 + 'monitor/' + instrument + '/ufwhm' + str(iline) + '.png'
            if (os.path.exists(plotfile) == False) | (clobber == True):
                print("----> monitor: Making " + os.path.basename(plotfile))

                fig = plt.figure(figsize=(35,20))

                gdcal = allcal[une]
                caljd = gdcal['JD']-2.4e6

                for ichip in range(nchips):
                    chip = chips[ichip]

                    ax = plt.subplot2grid((nchips,1), (ichip,0))
                    ax.set_xlim(xmin, xmax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if ichip == 1: ax.set_ylabel(r'FWHM ($\rm \AA$)', labelpad=12)
                    if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])

                    w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, :, 2])
                    ymin = w * 0.5
                    ymax = w * 1.5
                    yspan = ymax - ymin
                    ax.set_ylim(ymin, ymax)

                    ax.axvline(x=59146, color='teal', linewidth=2)
                    ax.axvline(x=startFPS, color='teal', linewidth=2)
                    if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                    if instrument == 'apogee-n' and ichip == 0:
                        ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                    if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                    ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

                    for ifib in range(nplotfibs):
                        w = np.nanmedian(2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 2])
                        #ax.axhline(y=w, color=colors[ifib], linewidth=2, zorder=2)
                        #ax.axhline(y=w, color='k', linewidth=3, zorder=1)
                        yvals = 2.0 * np.sqrt(2 * np.log(2)) * gdcal['GAUSS'][:, iline, ichip, ifib, 2]
                        ax.scatter(caljd, yvals, marker='o', s=markersz, c=colors[ifib], label=str(fibers[ifib]), zorder=3)

                    if ichip == 0: 
                        ax.legend(loc=[0.24,0.05], ncol=nplotfibs, labelspacing=0.5, handletextpad=-0.5, markerscale=12, 
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

                fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

        ###########################################################################################
        # sciobs.png
        plotfile = specdir5 + 'monitor/' + instrument + '/sciobs.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,15))
            ymax = 100
            ymin = 0
            yspan = ymax - ymin

            ax = plt.subplot2grid((1,1), (0,0))
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
            ax.minorticks_on()
            ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
            ax.tick_params(axis='both',which='major',length=axmajlen)
            ax.tick_params(axis='both',which='minor',length=axminlen)
            ax.tick_params(axis='both',which='both',width=axthick)
            for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
            ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
            ax.set_ylabel(r'$N_{\rm obs}$')
            ax.axvline(x=59146, color='teal', linewidth=2)
            ax.axvline(x=startFPS, color='teal', linewidth=2)
            ax.text(59146-xspan*0.005, ymax-yspan*0.02, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
            if instrument == 'apogee-n': ax.text(59353, ymax-yspan*0.02, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
            ax.text(startFPS+xspan*0.005, ymax-yspan*0.02, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)

            for iyear in range(nyears):
                ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                ax.text(yearjd[iyear], ymax+yspan*0.02, cyears[iyear], ha='center', fontsize=fsz80)

            umjd = np.unique(allsci['MJD'])
            nmjd = len(umjd)
            nexp = np.zeros(nmjd)
            nvis = np.zeros(nmjd)
            for i in range(nmjd):
                gd, = np.where(umjd[i] == allsci['MJD'])
                nexp[i] = len(gd)
                uplate = np.unique(allsci['PLATE'][gd])
                nvis[i] = len(uplate)
                if i < nmjd-1:
                    ax.plot([umjd[i],umjd[i]], [0,nexp[i]], c='k')#, label='exposures')
                    ax.plot([umjd[i],umjd[i]], [0,nvis[i]], c='r')#, label='visits')
                else:
                    ax.plot([umjd[i],umjd[i]], [0,nexp[i]], c='k', label='exposures')
                    ax.plot([umjd[i],umjd[i]], [0,nvis[i]], c='r', label='visits')
            #ax.scatter(umjd, nexp, marker='o', s=markersz, c='grey', alpha=alf, label='exposures')
            #ax.scatter(umjd, nvis, marker='o', s=markersz, c='teal', alpha=alf, label='visits')

            ax.legend(loc='upper left', ncol=2, columnspacing=0.5, labelspacing=1.3, handletextpad=0.3, markerscale=1, 
                      fontsize=fsz80, edgecolor='k', borderaxespad=1.3, framealpha=1)

            fig.subplots_adjust(left=0.045,right=0.99,bottom=0.086,top=0.94,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # trace.png
        plotfile = specdir5 + 'monitor/' + instrument + '/trace.png'
        if (allepsf is not None) & ((os.path.exists(plotfile) == False) | (clobber == True)):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,17))

            g, = np.where(allepsf['CENT'] > 0)
            ymax = np.nanmax(allepsf['CENT'][g]) + 0.5
            ymin = np.nanmin(allepsf['CENT'][g]) - 0.5
            yspan = ymax - ymin

            caljd = Time(allepsf['MJD'][g], format='mjd').jd - 2.4e6

            minjd1 = np.min(caljd)
            maxjd1 = np.max(caljd)
            jdspan1 = maxjd1 - minjd1
            xmin1 = minjd1 - jdspan1 * 0.01
            xmax1 = maxjd1 + jdspan1 * 0.055
            xspan1 = xmax1-xmin1

            ax1 = plt.subplot2grid((2,1), (0,0))
            ax2 = plt.subplot2grid((2,1), (1,0))
            axes = [ax1, ax2]

            ax1.xaxis.set_major_locator(ticker.MultipleLocator(500))
            ax1.set_xlim(xmin1, xmax1)
            ax1.set_xlabel(r'JD - 2,400,000')
            ax2.set_xlabel(r'LN2 Level')
            ax1.axvline(x=59146, color='teal', linewidth=2)
            ax1.axvline(x=startFPS, color='teal', linewidth=2)
            ax1.text(59146-xspan1*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
            if instrument == 'apogee-n': ax1.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
            ax1.text(startFPS+xspan1*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
            for ax in axes:
                ax.set_ylim(ymin, ymax)
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.set_ylabel(r'Trace Center')

            for iyear in range(nyears):
                ax1.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                ax1.text(yearjd[iyear], ymax+yspan*0.025, cyears[iyear], ha='center', fontsize=fsz80)

            ax1.scatter(caljd, allepsf['CENT'][g], marker='o', s=markersz*4, c='blueviolet')
            ax2.scatter(allepsf['LN2LEVEL'][g], allepsf['CENT'][g], marker='o', s=markersz*4, c='blueviolet')

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.07,top=0.96,hspace=0.2,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # biasmean.png
        plotfile = specdir5 + 'monitor/' + instrument + '/biasmean.png'
        if (alldark is not None) & ((os.path.exists(plotfile) == False) | (clobber == True)):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,20))
            ymax = 1000.0
            ymin = 0.1
            yspan = ymax - ymin

            gdcal = alldark[dark]
            caljd = gdcal['JD'] - 2.4e6

            for ichip in range(nchips):
                chip = chips[ichip]

                ax = plt.subplot2grid((nchips,1), (ichip,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                if ichip == 1: ax.set_ylabel(r'Mean (column median)', labelpad=12)
                if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                ax.axvline(x=59146, color='teal', linewidth=2)
                ax.axvline(x=startFPS, color='teal', linewidth=2)
                if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.12, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                if instrument == 'apogee-n' and ichip == 0:
                    ax.text(59353, ymax-yspan*0.12, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.12, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.3, cyears[iyear], ha='center', va='bottom', fontsize=fsz80)

                for ibias in range(4):
                    ax.semilogy(caljd, gdcal['MEAN'][:, ibias, ichip], marker='o', ms=3, alpha=alf, 
                                mec=colors1[ibias], mfc=colors1[ibias], linestyle='', label='quad '+str(ibias+1))

                if ichip == 0: 
                    ax.legend(loc=[0.5,0.05], ncol=5, labelspacing=0.8, handletextpad=-0.5, markerscale=4, 
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # biassig.png
        plotfile = specdir5 + 'monitor/' + instrument + '/biassig.png'
        if (alldark is not None) & ((os.path.exists(plotfile) == False) | (clobber == True)):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,20))
            ymax = 1000.0
            ymin = 0.1
            yspan = ymax - ymin

            gdcal = alldark[dark]
            caljd = gdcal['JD'] - 2.4e6

            for ichip in range(nchips):
                chip = chips[ichip]

                ax = plt.subplot2grid((nchips,1), (ichip,0))
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                if ichip == nchips-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                if ichip == 1: ax.set_ylabel(r'$\sigma$ (column median)', labelpad=12)
                if ichip < nchips-1: ax.axes.xaxis.set_ticklabels([])
                ax.axvline(x=59146, color='teal', linewidth=2)
                ax.axvline(x=startFPS, color='teal', linewidth=2)
                if ichip == 0: ax.text(59146-xspan*0.005, ymax-yspan*0.12, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
                if instrument == 'apogee-n' and ichip == 0:
                    ax.text(59353, ymax-yspan*0.12, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
                if ichip == 0: ax.text(startFPS+xspan*0.005, ymax-yspan*0.12, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)
                ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                for iyear in range(nyears):
                    ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                    if ichip == 0: ax.text(yearjd[iyear], ymax+yspan*0.3, cyears[iyear], ha='center', va='bottom', fontsize=fsz80)

                for ibias in range(4):
                    ax.semilogy(caljd, gdcal['SIG'][:, ibias, ichip], marker='o', ms=3, alpha=alf, 
                                mec=colors1[ibias], mfc=colors1[ibias], linestyle='', label='quad '+str(ibias+1))

                if ichip == 0: 
                    ax.legend(loc=[0.5,0.05], ncol=4, labelspacing=0.8, handletextpad=-0.5, markerscale=4, 
                              fontsize=fsz80, edgecolor='k', framealpha=1, borderpad=0.7, borderaxespad=1, columnspacing=0.1)

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.066,top=0.96,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # moonsky.png
        plotfile = specdir5 + 'monitor/' + instrument + '/moonsky.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,17))
            ymax = 11
            ymin = 16.8
            if instrument == 'apogee-s': 
                ymax = 12
                ymin = 19
            yspan = ymax - ymin

            ax1 = plt.subplot2grid((2,1), (0,0))
            ax2 = plt.subplot2grid((2,1), (1,0))
            axes = [ax1, ax2]

            ax1.axes.xaxis.set_ticklabels([])
            ax2.set_xlabel(r'Moon Phase')

            for ax in axes:
                ax.set_xlim(0, 1)
                ax.set_ylim(ymin, ymax)
                ax.minorticks_on()
                ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                ax.tick_params(axis='both',which='major',length=axmajlen)
                ax.tick_params(axis='both',which='minor',length=axminlen)
                ax.tick_params(axis='both',which='both',width=axthick)
                for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                ax.text(-0.03, 0.5, 'Sky Brightness', ha='right', va='center', rotation=90, transform=ax.transAxes)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))

            sc1 = ax1.scatter(allsci['MOONPHASE'], allsci['SKY'][:, 1], marker='o', s=markersz, c=allsci['MOONDIST'], 
                              cmap='rainbow', alpha=0.8, vmin=0, vmax=90.01)

            gd, = np.where((allsci['ZERO'] != -np.inf) & (allsci['ZERO'] < 20) & (allsci['ZERO'] > 0))
            sc2 = ax2.scatter(allsci['MOONPHASE'][gd], allsci['SKY'][gd][:, 1], marker='o', s=markersz, c=allsci['ZERO'][gd], 
                              cmap='rainbow', alpha=0.8, vmin=17, vmax=19)

            ax_divider = make_axes_locatable(ax1)
            cax = ax_divider.append_axes("right", size="2%", pad="1%")
            cb1 = colorbar(sc1, cax=cax, orientation="vertical")
            cax.minorticks_on()
            cax.yaxis.set_major_locator(ticker.MultipleLocator(15))
            cax.tick_params(axis='both',which='major',length=axmajlen)
            cax.tick_params(axis='both',which='minor',length=axminlen)
            cax.tick_params(axis='both',which='both',width=axthick)
            for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
            ax1.text(1.076, 0.5, r'Moon Distance (deg.)',ha='left', va='center', rotation=-90, transform=ax1.transAxes)

            ax_divider = make_axes_locatable(ax2)
            cax = ax_divider.append_axes("right", size="2%", pad="1%")
            cb1 = colorbar(sc2, cax=cax, orientation="vertical")
            cax.minorticks_on()
            cax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
            cax.tick_params(axis='both',which='major',length=axmajlen)
            cax.tick_params(axis='both',which='minor',length=axminlen)
            cax.tick_params(axis='both',which='both',width=axthick)
            for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
            ax2.text(1.076, 0.5, r'Zeropoint (cloudiness)',ha='left', va='center', rotation=-90, transform=ax2.transAxes)

            fig.subplots_adjust(left=0.045,right=0.935,bottom=0.07,top=0.96,hspace=0.17,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        ###########################################################################################
        # zero.png
        plotfile = specdir5 + 'monitor/' + instrument + '/zero.png'
        if (os.path.exists(plotfile) == False) | (clobber == True):
            print("----> monitor: Making " + os.path.basename(plotfile))

            fig = plt.figure(figsize=(35,12))
            ymax = 21
            ymin = 10
            yspan = ymax - ymin

            ax = plt.subplot2grid((1,1), (0,0))
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
            ax.minorticks_on()
            ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
            ax.tick_params(axis='both',which='major',length=axmajlen)
            ax.tick_params(axis='both',which='minor',length=axminlen)
            ax.tick_params(axis='both',which='both',width=axthick)
            for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
            ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
            ax.set_ylabel(r'Zeropoint (mag.)', labelpad=12)
            #ax.axes.xaxis.set_ticklabels([])
            ax.axvline(x=59146, color='teal', linewidth=2)
            ax.axvline(x=startFPS, color='teal', linewidth=2)
            ax.text(59146-xspan*0.005, ymax-yspan*0.04, 'plate-III+IV', fontsize=fsz80, color='teal', va='top', ha='right', bbox=bboxpar)
            if instrument == 'apogee-n': ax.text(59353, ymax-yspan*0.04, 'plate-V', fontsize=fsz80, color='teal', va='top', ha='center', bbox=bboxpar)
            ax.text(startFPS+xspan*0.005, ymax-yspan*0.04, 'FPS-V', fontsize=fsz80, color='teal', va='top', ha='left', bbox=bboxpar)

            for iyear in range(nyears):
                ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                ax.text(yearjd[iyear], ymax+yspan*0.02, cyears[iyear], ha='center', fontsize=fsz80)

            t = Time(allsci['DATEOBS'], format='fits')
            jd = t.jd - 2.4e6
            ax.scatter(jd, allsci['ZERO'], marker='o', s=markersz, c='blueviolet')

            fig.subplots_adjust(left=0.075,right=0.99,bottom=0.115,top=0.94,hspace=0.08,wspace=0.00)
            plt.savefig(plotfile)
            plt.close('all')

        if load.telescope == 'lco25m':
            ###########################################################################################
            # pipelineSNR.png
            plotfile = specdir5 + 'monitor/' + instrument + '/pipelineSNR.png'
            if (allsnr is not None) & ((os.path.exists(plotfile) == False) | (clobber == True)):
                print("----> monitor: Making " + os.path.basename(plotfile))

                plateobs, = np.where(allsnr['MJD'] < startFPS)
                allsnrplate = allsnr[plateobs]
                part1, = np.where(allsnr['MJD'] > startFPS)
                fpsfield = np.array(allsnr['FIELD'][part1]).astype(int)
                if instrument == 'apogee-n':
                    part2, = np.where((fpsfield > 100000) & (fpsfield < 110000))
                    allsnrfps = allsnr[part1][part2]
                else: allsnrfps = allsnr[part1]
                allsnrg = vstack([Table(allsnrplate), Table(allsnrfps)])
                g, = np.where(np.nanmedian(allsnrg['NSNBINS'][:,snbins[0]:snbins[1]], axis=1) > 5)
                allsnrg = allsnrg[g]

                g, = np.where((allsnrg['SN'][:,1] > 0) & 
                              (allsnrg['NREADS'] > 40)  & 
                              (allsnrg['NREADS'] < 50) & 
                              #(qdata0['N_10pt0_11pt5'] > 10) & 
                              (allsnrg['SEEING'] > 0))

                allsnrg = allsnrg[g]
                xvals = allsnrg['JD']
                yvals = allsnrg['SN'][:,1]
                c1 = allsnrg['SEEING']
                c2 = allsnrg['MOONPHASE']
                #c3 = qdata['LOGSNR_HMAG_COEF_ALL'][:,0]
                clabs = np.array(['Seeing','Moon Phase'])#,'log(S/N) $H$ Coef[0]'])
                nrows = 2

                ymin = 0
                ymax = 65
                yspan = ymax-ymin

                fig = plt.figure(figsize=(37,18))

                for irow in range(nrows):
                    cvals = c1
                    if irow == 1: cvals = c2
                    #if irow == 2: cvals = c3
                    ax = plt.subplot2grid((nrows,1), (irow,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if irow == nrows-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if irow == 0: ax.text(-0.035, 0.0, r'Full pipeline S/N scaled for $H$=12.2', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if irow < nrows-1: ax.axes.xaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    if irow == 0:
                        sc1 = ax.scatter(xvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow', vmin=0.5, vmax=2.0)
                    else:
                        sc1 = ax.scatter(xvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow')

                    plate, = np.where(xvals < startFPS)
                    fpsi, = np.where(xvals > startFPS)

                    xx = [np.min(xvals[plate]),np.max(xvals[plate])]
                    yy = [np.nanmedian(yvals[plate]), np.nanmedian(yvals[plate])]
                    linelab = 'plate median ('+str(int(round(np.nanmedian(yvals[plate]))))+')'
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, label=linelab)

                    if len(fpsi) > 0: 
                        xx = [np.min(xvals[fpsi]),np.max(xvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        linelab = 'FPS median ('+str(int(round(np.nanmedian(yvals[fpsi]))))+')'
                        pl2 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(5,1)), label=linelab)
                        if irow == 0:
                            ax.legend(loc=[0.65,0.10], ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                                      fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if irow == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    ax_divider = make_axes_locatable(ax)
                    cax = ax_divider.append_axes("right", size="2%", pad="1%")
                    cb1 = colorbar(sc1, cax=cax, orientation="vertical")
                    cax.minorticks_on()
                    if clabs[irow] == 'Moon Phase': cax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
                    cax.tick_params(axis='both',which='both',direction='out',bottom=False,top=False,left=False,right=True,pad=10,labelsize=fsz80)
                    cax.tick_params(axis='both',which='major',length=axmajlen)
                    cax.tick_params(axis='both',which='minor',length=axminlen)
                    cax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
                    ax.text(1.065, 0.5, clabs[irow],ha='left', va='center', rotation=-90, transform=ax.transAxes)

                fig.subplots_adjust(left=0.052,right=0.951,bottom=0.072,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(plotfile)
                plt.close('all')

            ###########################################################################################
            # quickredSNR.png
            qfile = specdir5 + 'quickred/' + load.telescope + '/apQ-' + load.telescope + '.fits'
            if ((os.path.exists(qplotfile) == False) | (clobber == True)) & (os.path.exists(qfile)):
                print("----> monitor: Making " + os.path.basename(qplotfile))

                qdata0 = fits.getdata(qfile)
                g, = np.where((qdata0['snr_fid'] > 0) & 
                              (qdata0['NREAD'] > 40)  & 
                              (qdata0['NREAD'] < 50) & 
                              (qdata0['N_10pt0_11pt5'] > 10) & 
                              (qdata0['SEEING'] > 0))
                qdata = qdata0[g]
                x = qdata['mjd']
                t = Time(x, format='mjd')
                xxvals = t.jd - 2.4e6
                yvals = qdata['snr_fid']/np.sqrt(qdata['NREAD']-2)
                c1 = qdata['SEEING']/(qdata['SECZ']**0.6)
                c2 = qdata['MOONPHASE']
                c3 = qdata['LOGSNR_HMAG_COEF_ALL'][:,0]
                clabs = np.array(['Seeing APOGEE','Moon Phase','log(S/N) $H$ Coef[0]'])
                nrows = 2

                ymin = 0
                ymax = 10
                yspan = ymax-ymin

                fig = plt.figure(figsize=(37,18))

                for irow in range(nrows):
                    cvals = c1
                    if irow == 1: cvals = c2
                    #if irow == 2: cvals = c3
                    ax = plt.subplot2grid((nrows,1), (irow,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if irow == nrows-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if irow == 0: ax.text(-0.035, 0.0, r'Quickred S/N / $\sqrt{\rm nreads-2}$', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if irow < nrows-1: ax.axes.xaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    if irow == 0:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow', vmin=0.5, vmax=1.5)
                    else:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow')

                    plate, = np.where(xxvals < startFPS)
                    plate1 = plate
                    fpsi, = np.where(xxvals > startFPS)
                    if load.telescope == 'lco25m':
                        plate, = np.where(xxvals < 59000)
                        plate1, = np.where((xxvals > 59000) & (xxvals < 59500))

                    xx = [np.min(xxvals[plate]),np.max(xxvals[plate])]
                    yy = [np.nanmedian(yvals[plate]), np.nanmedian(yvals[plate])]
                    linelab = 'plate median ('+str("%.3f" % round(np.nanmedian(yvals[plate]),3))+')'
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, label=linelab)
                    if load.telescope == 'lco25m':
                        xx = [np.min(xxvals[plate1]),np.max(xxvals[plate1])]
                        yy = [np.nanmedian(yvals[plate1]), np.nanmedian(yvals[plate1])]
                        linelab = 'plate-V median ('+str("%.3f" % round(np.nanmedian(yvals[plate1]),3))+')'
                        pl2 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(1,1)), label=linelab)

                    if len(fpsi) > 0: 
                        xx = [np.min(xxvals[fpsi]),np.max(xxvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        linelab = 'FPS median ('+str("%.3f" % round(np.nanmedian(yvals[fpsi]),3))+')'
                        pl3 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(5,1)), label=linelab)
                        if irow == 0:
                            ax.legend(loc=[0.65,0.10], ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                                      fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if irow == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    ax_divider = make_axes_locatable(ax)
                    cax = ax_divider.append_axes("right", size="2%", pad="1%")
                    cb1 = colorbar(sc1, cax=cax, orientation="vertical")
                    cax.minorticks_on()
                    if clabs[irow] == 'Moon Phase': cax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
                    cax.tick_params(axis='both',which='both',direction='out',bottom=False,top=False,left=False,right=True,pad=10,labelsize=fsz80)
                    cax.tick_params(axis='both',which='major',length=axmajlen)
                    cax.tick_params(axis='both',which='minor',length=axminlen)
                    cax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
                    ax.text(1.065, 0.5, clabs[irow], ha='left', va='center', rotation=-90, transform=ax.transAxes)

                fig.subplots_adjust(left=0.052,right=0.951,bottom=0.072,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(qplotfile)
                plt.close('all')

            ###########################################################################################
            # quickredSNR1.png
            qplotfile = specdir5 + 'monitor/' + instrument + '/quickredSNR1.png'
            qfile = specdir5 + 'quickred/' + load.telescope + '/apQ-' + load.telescope + '.fits'
            if ((os.path.exists(qplotfile) == False) | (clobber == True)) & (os.path.exists(qfile)):
                print("----> monitor: Making " + os.path.basename(qplotfile))

                qdata0 = fits.getdata(qfile)
                g, = np.where((qdata0['snr_fid'] > 0) & 
                              (qdata0['NREAD'] > 40)  & 
                              (qdata0['NREAD'] < 50) & 
                              (qdata0['N_10pt0_11pt5'] > 10) & 
                              (qdata0['SEEING_BAADE'] > 0) & 
                              (qdata0['SEEING_CLAY'] > 0))
                qdata = qdata0[g]
                x = qdata['mjd']
                t = Time(x, format='mjd')
                xxvals = t.jd - 2.4e6
                yvals = qdata['snr_fid']/np.sqrt(qdata['NREAD']-2)
                c1 = np.nanmean([qdata['SEEING_BAADE']/(qdata['SECZ_BAADE']**0.6), qdata['SEEING_CLAY']/(qdata['SECZ_CLAY']**0.6)], axis=0)
                c2 = qdata['MOONPHASE']
                c3 = qdata['LOGSNR_HMAG_COEF_ALL'][:,0]
                clabs = np.array(['Seeing Magellan','Moon Phase','log(S/N) $H$ Coef[0]'])
                nrows = 2

                ymin = 0
                ymax = 10
                yspan = ymax-ymin

                fig = plt.figure(figsize=(37,18))

                for irow in range(nrows):
                    cvals = c1
                    if irow == 1: cvals = c2
                    #if irow == 2: cvals = c3
                    ax = plt.subplot2grid((nrows,1), (irow,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if irow == nrows-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if irow == 0: ax.text(-0.035, 0.0, r'Quickred S/N / $\sqrt{\rm nreads-2}$', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if irow < nrows-1: ax.axes.xaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    if irow == 0:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow', vmin=0.3, vmax=1.2)
                    else:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow')

                    plate, = np.where(xxvals < startFPS)
                    plate1 = plate
                    fpsi, = np.where(xxvals > startFPS)
                    if load.telescope == 'lco25m':
                        plate, = np.where(xxvals < 59000)
                        plate1, = np.where((xxvals > 59000) & (xxvals < 59500))

                    xx = [np.min(xxvals[plate]),np.max(xxvals[plate])]
                    yy = [np.nanmedian(yvals[plate]), np.nanmedian(yvals[plate])]
                    linelab = 'plate median ('+str("%.3f" % round(np.nanmedian(yvals[plate]),3))+')'
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, label=linelab)
                    if load.telescope == 'lco25m':
                        xx = [np.min(xxvals[plate1]),np.max(xxvals[plate1])]
                        yy = [np.nanmedian(yvals[plate1]), np.nanmedian(yvals[plate1])]
                        linelab = 'plate-V median ('+str("%.3f" % round(np.nanmedian(yvals[plate1]),3))+')'
                        pl2 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(1,1)), label=linelab)

                    if len(fpsi) > 0: 
                        xx = [np.min(xxvals[fpsi]),np.max(xxvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        linelab = 'FPS median ('+str("%.3f" % round(np.nanmedian(yvals[fpsi]),3))+')'
                        pl3 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(5,1)), label=linelab)
                        if irow == 0:
                            ax.legend(loc=[0.65,0.10], ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                                      fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if irow == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    ax_divider = make_axes_locatable(ax)
                    cax = ax_divider.append_axes("right", size="2%", pad="1%")
                    cb1 = colorbar(sc1, cax=cax, orientation="vertical")
                    cax.minorticks_on()
                    if clabs[irow] == 'Moon Phase': cax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
                    cax.tick_params(axis='both',which='both',direction='out',bottom=False,top=False,left=False,right=True,pad=10,labelsize=fsz80)
                    cax.tick_params(axis='both',which='major',length=axmajlen)
                    cax.tick_params(axis='both',which='minor',length=axminlen)
                    cax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
                    ax.text(1.065, 0.5, clabs[irow],ha='left', va='center', rotation=-90, transform=ax.transAxes)

                fig.subplots_adjust(left=0.052,right=0.951,bottom=0.072,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(qplotfile)
                plt.close('all')

            ###########################################################################################
            # quickredSNR2.png
            qplotfile = specdir5 + 'monitor/' + instrument + '/quickredSNR2.png'
            qfile = specdir5 + 'quickred/' + load.telescope + '/apQ-' + load.telescope + '.fits'
            if ((os.path.exists(qplotfile) == False) | (clobber == True)) & (os.path.exists(qfile)):
                print("----> monitor: Making " + os.path.basename(qplotfile))

                qdata0 = fits.getdata(qfile)
                g, = np.where((qdata0['SNR_FID_1'] > 0) & 
                              (qdata0['NREAD'] > 40)  & 
                              (qdata0['NREAD'] < 50) & 
                              #(qdata0['N_10pt0_11pt5'] > 10) & 
                              (qdata0['SEEING'] > 0))
                qdata = qdata0[g]
                x = qdata['mjd']
                t = Time(x, format='mjd')
                xxvals = t.jd - 2.4e6
                yvals = qdata['SNR_FID_1']/np.sqrt(qdata['NREAD']-2)
                c1 = qdata['SEEING']
                c2 = qdata['MOONPHASE']
                c3 = qdata['LOGSNR_HMAG_COEF_ALL'][:,0]
                clabs = np.array(['Seeing','Moon Phase','log(S/N) $H$ Coef[0]'])
                nrows = 2

                ymin = 0
                ymax = 10
                yspan = ymax-ymin

                fig = plt.figure(figsize=(37,18))

                for irow in range(nrows):
                    cvals = c1
                    if irow == 1: cvals = c2
                    #if irow == 2: cvals = c3
                    ax = plt.subplot2grid((nrows,1), (irow,0))
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    if irow == nrows-1: ax.set_xlabel(r'JD - 2,400,000', labelpad=12)
                    if irow == 0: ax.text(-0.035, 0.0, r'Quickred S/N / $\sqrt{\rm nreads-2}$', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if irow < nrows-1: ax.axes.xaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    if irow == 0:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow', vmin=0.5, vmax=2.0)
                    else:
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*2, c=cvals, cmap='rainbow')

                    plate, = np.where(xxvals < startFPS)
                    plate1 = plate
                    fpsi, = np.where(xxvals > startFPS)
                    if load.telescope == 'lco25m':
                        plate, = np.where(xxvals < 59000)
                        plate1, = np.where((xxvals > 59000) & (xxvals < 59500))

                    xx = [np.min(xxvals[plate]),np.max(xxvals[plate])]
                    yy = [np.nanmedian(yvals[plate]), np.nanmedian(yvals[plate])]
                    linelab = 'plate median ('+str("%.3f" % round(np.nanmedian(yvals[plate]),3))+')'
                    pl1 = ax.plot(xx, yy, c='k', linewidth=4, label=linelab)
                    if load.telescope == 'lco25m':
                        xx = [np.min(xxvals[plate1]),np.max(xxvals[plate1])]
                        yy = [np.nanmedian(yvals[plate1]), np.nanmedian(yvals[plate1])]
                        linelab = 'plate-V median ('+str("%.3f" % round(np.nanmedian(yvals[plate1]),3))+')'
                        pl2 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(1,1)), label=linelab)

                    if len(fpsi) > 0: 
                        xx = [np.min(xxvals[fpsi]),np.max(xxvals[fpsi])]
                        yy = [np.nanmedian(yvals[fpsi]), np.nanmedian(yvals[fpsi])]
                        linelab = 'FPS median ('+str("%.3f" % round(np.nanmedian(yvals[fpsi]),3))+')'
                        pl3 = ax.plot(xx, yy, c='k', linewidth=4, linestyle=(0,(5,1)), label=linelab)
                        if irow == 0:
                            ax.legend(loc=[0.65,0.10], ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=1, columnspacing=0.3,
                                      fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)

                    for iyear in range(nyears):
                        ax.axvline(x=yearjd[iyear], color='k', linestyle='dashed', alpha=alf)
                        if irow == 0: ax.text(yearjd[iyear], ymax+yspan*0.03, cyears[iyear], ha='center', fontsize=fsz80)

                    ax_divider = make_axes_locatable(ax)
                    cax = ax_divider.append_axes("right", size="2%", pad="1%")
                    cb1 = colorbar(sc1, cax=cax, orientation="vertical")
                    cax.minorticks_on()
                    if clabs[irow] == 'Moon Phase': cax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
                    cax.tick_params(axis='both',which='both',direction='out',bottom=False,top=False,left=False,right=True,pad=10,labelsize=fsz80)
                    cax.tick_params(axis='both',which='major',length=axmajlen)
                    cax.tick_params(axis='both',which='minor',length=axminlen)
                    cax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: cax.spines[axis].set_linewidth(axthick)
                    ax.text(1.065, 0.5, clabs[irow],ha='left', va='center', rotation=-90, transform=ax.transAxes)

                fig.subplots_adjust(left=0.052,right=0.951,bottom=0.072,top=0.96,hspace=0.08,wspace=0.00)
                plt.savefig(qplotfile)
                plt.close('all')

            ###########################################################################################
            # quickredSNR4.png
            qplotfile = specdir5 + 'monitor/' + instrument + '/quickredSNR4.png'
            qfile = specdir5 + 'quickred/' + load.telescope + '/apQ-' + load.telescope + '.fits'
            if ((os.path.exists(qplotfile) == False) | (clobber == True)) & (os.path.exists(qfile)):
                print("----> monitor: Making " + os.path.basename(qplotfile))

                qdata0 = fits.getdata(qfile)
                g, = np.where((qdata0['SNR_FID_1'] > 0) & 
                              (qdata0['NREAD'] > 40)  & 
                              (qdata0['NREAD'] < 50) & 
                              (qdata0['N_10pt0_11pt5'] > 10) & 
                              (qdata0['SEEING'] > 0) & 
                              (qdata0['SECZ'] > 0))
                qdata = qdata0[g]
                xcols = np.array(['SEEING','MOONPHASE'])
                yvals0 = qdata['SNR_FID_1']/np.sqrt(qdata['NREAD']-2)
                ncols = 2

                qcolors = np.array(['k','dodgerblue','crimson'])
                labels = np.array(['Plate','Plate-V','FPI'])

                g1, = np.where(qdata['MJD'] < 59000)
                g2, = np.where((qdata['MJD'] > 59000) & (qdata['MJD'] < 59500))
                g3, = np.where(qdata['MJD'] > 59500)

                fig = plt.figure(figsize=(37,18))

                for icol in range(ncols):
                    ax = plt.subplot2grid((1,ncols), (0,icol))
                    ax.set_xlim(0.3,2)
                    ax.set_ylim(0, 10)
                    #ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    #if icol == 0: ax.set_xlabel(r'Seeing', labelpad=12)
                    #if icol == 1: ax.set_xlabel(r'Moon Phase', labelpad=12)
                    ax.set_xlabel(r'Seeing APOGEE', labelpad=12)
                    if icol == 0: ax.text(-0.045, 0.5, r'Quickred S/N / $\sqrt{\rm nreads-2}$', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if icol == 1: ax.axes.yaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for j in range(3):
                        xxvals = qdata['SEEING'][g1]/(qdata['SECZ'][g1]**0.6)
                        yvals = yvals0[g1]
                        if j == 1: 
                            xxvals = qdata['SEEING'][g2]/(qdata['SECZ'][g2]**0.6)
                            yvals = yvals0[g2]
                        if j == 2: 
                            xxvals = qdata['SEEING'][g3]/(qdata['SECZ'][g3]**0.6)
                            yvals = yvals0[g3]
                        if icol == 0:
                            popt,pcov = curve_fit(linefit, xxvals, yvals)#, bounds=bounds)#, sigma=ey[mask])
                            yfit = linefit(xxvals, *popt)
                            ax.plot(xxvals, yfit, c=qcolors[j], linewidth=3)
                        if icol == 1 and (j == 1 or j == 2): xxvals -= np.nanmedian(xxvals)-np.nanmedian(qdata[xcols[0]][g1])
                        if icol == 1:
                            popt,pcov = curve_fit(linefit, xxvals, yvals)#, bounds=bounds)#, sigma=ey[mask])
                            yfit = linefit(xxvals, *popt)
                            ax.plot(xxvals, yfit, c=qcolors[j], linewidth=3)
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*10, c=qcolors[j], label=labels[j])

                    if icol == 0:
                        ax.legend(loc='upper right', ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=4, columnspacing=0.3,
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)


                fig.subplots_adjust(left=0.05,right=0.985,bottom=0.072,top=0.985,hspace=0.08,wspace=0.05)
                plt.savefig(qplotfile)
                plt.close('all')

            ###########################################################################################
            # quickredSNR5.png
            qplotfile = specdir5 + 'monitor/' + instrument + '/quickredSNR5.png'
            qfile = specdir5 + 'quickred/' + load.telescope + '/apQ-' + load.telescope + '.fits'
            if ((os.path.exists(qplotfile) == False) | (clobber == True)) & (os.path.exists(qfile)):
                print("----> monitor: Making " + os.path.basename(qplotfile))

                qdata0 = fits.getdata(qfile)
                g, = np.where((qdata0['SNR_FID_1'] > 0) & 
                              (qdata0['NREAD'] > 40)  & 
                              (qdata0['NREAD'] < 50) & 
                              (qdata0['N_10pt0_11pt5'] > 10) & 
                              (qdata0['SEEING_BAADE'] > 0) & 
                              (qdata0['SECZ_BAADE'] > 0) & 
                              (qdata0['SEEING_CLAY'] > 0) & 
                              (qdata0['SECZ_CLAY'] > 0))
                qdata = qdata0[g]

                xcols = np.array(['SEEING_BAADE','MOONPHASE'])
                yvals0 = qdata['SNR_FID_1']/np.sqrt(qdata['NREAD']-2)
                ncols = 2

                qcolors = np.array(['k','dodgerblue','crimson'])
                labels = np.array(['Plate','Plate-V','FPI'])

                g1, = np.where(qdata['MJD'] < 59000)
                g2, = np.where((qdata['MJD'] > 59000) & (qdata['MJD'] < 59500))
                g3, = np.where(qdata['MJD'] > 59500)

                fig = plt.figure(figsize=(37,18))

                for icol in range(ncols):
                    ax = plt.subplot2grid((1,ncols), (0,icol))
                    ax.set_xlim(0.3,2)
                    ax.set_ylim(0, 10)
                    #ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
                    ax.minorticks_on()
                    ax.tick_params(axis='both',which='both',direction='in',bottom=True,top=True,left=True,right=True,pad=10,labelsize=fsz80)
                    ax.tick_params(axis='both',which='major',length=axmajlen)
                    ax.tick_params(axis='both',which='minor',length=axminlen)
                    ax.tick_params(axis='both',which='both',width=axthick)
                    for axis in ['top','bottom','left','right']: ax.spines[axis].set_linewidth(axthick)
                    #if icol == 0: ax.set_xlabel(r'Seeing', labelpad=12)
                    #if icol == 1: ax.set_xlabel(r'Moon Phase', labelpad=12)
                    ax.set_xlabel(r'Seeing Magellan/Baade', labelpad=12)
                    if icol == 0: ax.text(-0.045, 0.5, r'Quickred S/N / $\sqrt{\rm nreads-2}$', transform=ax.transAxes, rotation=90, ha='right', va='center')
                    if icol == 1: ax.axes.yaxis.set_ticklabels([])
                    #ax.axvline(x=59146, color='teal', linewidth=2)
                    #ax.axvline(x=startFPS, color='teal', linewidth=2)
                    #ax.text(0.02, 0.95, chip.capitalize() + ' Chip', transform=ax.transAxes, fontsize=fsz80, ha='left', va='top', color=chip, bbox=bboxpar)

                    for j in range(3):
                        xxvals = np.nanmean([qdata['SEEING_BAADE'][g1]/(qdata['SECZ_BAADE'][g1]**0.6), qdata['SEEING_CLAY'][g1]/(qdata['SECZ_CLAY'][g1]**0.6)], axis=0)
                        yvals = yvals0[g1]
                        if j == 1: 
                            xxvals = np.nanmean([qdata['SEEING_BAADE'][g2]/(qdata['SECZ_BAADE'][g2]**0.6), qdata['SEEING_CLAY'][g2]/(qdata['SECZ_CLAY'][g2]**0.6)], axis=0)
                            yvals = yvals0[g2]
                        if j == 2: 
                            xxvals = np.nanmean([qdata['SEEING_BAADE'][g3]/(qdata['SECZ_BAADE'][g3]**0.6), qdata['SEEING_CLAY'][g3]/(qdata['SECZ_CLAY'][g3]**0.6)], axis=0)
                            yvals = yvals0[g3]
                        if icol == 0:
                            popt,pcov = curve_fit(linefit, xxvals, yvals)#, bounds=bounds)#, sigma=ey[mask])
                            yfit = linefit(xxvals, *popt)
                            ax.plot(xxvals, yfit, c=qcolors[j], linewidth=3)
                        if icol == 1 and (j == 1 or j == 2): xxvals -= np.nanmedian(xxvals)-np.nanmedian(qdata[xcols[0]][g1])
                        if icol == 1:
                            popt,pcov = curve_fit(linefit, xxvals, yvals)#, bounds=bounds)#, sigma=ey[mask])
                            yfit = linefit(xxvals, *popt)
                            ax.plot(xxvals, yfit, c=qcolors[j], linewidth=3)
                        sc1 = ax.scatter(xxvals, yvals, marker='o', s=markersz*10, c=qcolors[j], label=labels[j])

                    if icol == 0:
                        ax.legend(loc='upper right', ncol=1, labelspacing=0.5, handletextpad=0.5, markerscale=4, columnspacing=0.3,
                                  fontsize=fsz80, edgecolor='k', framealpha=1, borderaxespad=0.8, borderpad=0.6)


                fig.subplots_adjust(left=0.05,right=0.985,bottom=0.072,top=0.985,hspace=0.08,wspace=0.05)
                plt.savefig(qplotfile)
                plt.close('all')

    print("----> monitor done")

''' GETQACALSTRUCT: put SDSS-IV and SDSS-V QAcal files in structure '''
def newSumFiles(files, masterfile, master, keycol, keyfunc):
    """ Return the summary files that need to be opened: those whose key (from the file
    name) is not in the master table yet, or that changed after the master was written. """
    files = np.array(sorted(files))
    if master is None or len(files) == 0 or os.path.exists(masterfile) is False:
        return files
    mtime = os.path.getmtime(masterfile)
    if isinstance(keycol, str):
        have = set(np.char.strip(np.array(master[keycol]).astype(str)))
    else:
        have = set(np.char.add(np.char.add(np.char.strip(np.array(master[keycol[0]]).astype(str)), '-'),
                               np.char.strip(np.array(master[keycol[1]]).astype(str))))
    keep = [f for f in files if (keyfunc(os.path.basename(f)) not in have) or (os.path.getmtime(f) > mtime)]
    print("----> monitor: " + str(len(keep)) + " of " + str(len(files)) + " " + os.path.basename(masterfile) + " input files are new or changed")
    return np.array(keep)


def writeCalFits(outfile, cal, dark):
    """ Write the master Cal file: HDU1 = QAcal rows, HDU2 = QAdarkflat rows. """
    hdulist = fits.HDUList([fits.PrimaryHDU()])
    hdulist.append(fits.table_to_hdu(Table(cal)) if cal is not None else fits.BinTableHDU())
    if dark is not None:
        hdulist.append(fits.table_to_hdu(Table(dark)))
    hdulist.writeto(outfile, overwrite=True)
    hdulist.close()


def getQAcalStruct(data=None):

    chips = np.array(['blue','green','red'])
    nchips = len(chips)
    fibers = np.array([10,80,150,220,290])
    nfibers = len(fibers)
    nlines = 2
    nquad = 4

    dt = np.dtype([('NAME',    str,30),
                   ('MJD',     str,30),
                   ('JD',      np.float64),
                   ('NFRAMES', np.int16),
                   ('NREAD',   np.int16),
                   ('EXPTIME', np.float32),
                   ('QRTZ',    np.int16),
                   ('UNE',     np.int16),
                   ('THAR',    np.int16),
                   ('FPI',     np.int16),
                   ('FLUX',    np.float32,(nchips,300)),
                   ('GAUSS',   np.float32,(nlines,nchips,nfibers,4)),
                   ('WAVE',    np.float64,(nlines,nchips,nfibers)),
                   ('FIBERS',  np.int16,(nfibers)),
                   ('LINES',   np.float32,(nlines,nchips))])

    outstr = np.zeros(len(data['NAME']), dtype=dt)

    outstr['NAME'] =    data['NAME']
    outstr['MJD'] =     data['MJD']
    outstr['JD'] =      data['JD']
    outstr['NFRAMES'] = data['NFRAMES']
    outstr['NREAD'] =   data['NREAD']
    outstr['EXPTIME'] = data['EXPTIME']
    outstr['QRTZ'] =    data['QRTZ']
    outstr['UNE'] =     data['UNE']
    outstr['THAR'] =    data['THAR']
    try: outstr['FPI'] =     data['FPI']
    except: pass
    outstr['FLUX'] =    data['FLUX']
    outstr['GAUSS'] =   data['GAUSS']
    outstr['WAVE'] =    data['WAVE']
    outstr['FIBERS'] =  data['FIBERS']
    outstr['LINES'] =   data['LINES']

    return outstr


''' GETQADARKflatSTRUCT: put SDSS-IV and SDSS-V QAdarkflat files in structure '''
def getQAdarkflatStruct(data=None):

    chips = np.array(['blue','green','red'])
    nchips = len(chips)
    nquad = 4

    dt = np.dtype([('NAME',    str, 30),
                   ('MJD',     str, 30),
                   ('JD',      np.float64),
                   ('NFRAMES', np.int16),
                   ('NREAD',   np.int16),
                   ('EXPTIME', np.float32),
                   ('QRTZ',    np.int16),
                   ('UNE',     np.int16),
                   ('THAR',    np.int16),
                   ('EXPTYPE', str, 30),
                   ('MEAN',    np.float32, (nquad,nchips)),
                   ('SIG',     np.float32, (nquad,nchips))])

    if data is None:
        outstr = np.zeros(0, dtype=dt)
        return outstr
        
    outstr = np.zeros(len(data['NAME']), dtype=dt)

    outstr['NAME'] =    data['NAME']
    outstr['MJD'] =     data['MJD']
    outstr['JD'] =      data['JD']
    outstr['NFRAMES'] = data['NFRAMES']
    outstr['NREAD'] =   data['NREAD']
    outstr['EXPTIME'] = data['EXPTIME']
    outstr['QRTZ'] =    data['QRTZ']
    outstr['UNE'] =     data['UNE']
    outstr['THAR'] =    data['THAR']
    outstr['EXPTYPE'] = data['EXPTYPE']
    outstr['MEAN'] =    data['MEAN']
    outstr['SIG'] =     data['SIG']

    return outstr

''' GETEXPSTRUCT: put SDSS-IV and SDSS-V MJDexp files in structure '''
def getExpStruct(data=None):

    chips = np.array(['blue','green','red'])
    nchips = len(chips)

    dt = np.dtype([('MJD',       np.int32),
                   ('DATEOBS',   str, 30),
                   ('JD',        np.float64),
                   ('NUM',       np.int32),
                   ('NFRAMES',   np.int16),
                   ('IMAGETYP',  str, 30),
                   ('PLATEID',   np.int16),
                   ('CARTID',    str, 5),
                   ('RA',        np.float64),
                   ('DEC',       np.float64),
                   ('SEEING',    np.float32),
                   ('ALT',       np.float32),
                   ('QRTZ',      np.int16),
                   ('THAR',      np.int16),
                   ('UNE',       np.int16),
                   ('FFS',       str, 30),
                   ('LN2LEVEL',  np.float32),
                   ('DITHPIX',   np.float32),
                   ('TRACEDIST', np.float32),
                   ('MED',       np.float32, (nchips,300))])

    outstr = np.zeros(len(data), dtype=dt)

    outstr['MJD'] =       data['MJD']
    outstr['DATEOBS'] =   data['DATEOBS']
    outstr['JD'] =        data['JD']
    outstr['NUM'] =       data['NUM']
    outstr['NFRAMES'] =   data['NFRAMES']
    outstr['IMAGETYP'] =  data['IMAGETYP']
    outstr['PLATEID'] =   data['PLATEID']
    # one value per row: str() of the whole column put a fragment of the column's string
    # form into every row, and rebuilt every old row that way each night
    outstr['CARTID'] =    np.array(data['CARTID']).astype(str)
    outstr['RA'] =        data['RA']
    outstr['DEC'] =       data['DEC']
    outstr['SEEING'] =    data['SEEING']
    outstr['ALT'] =       data['ALT']
    outstr['QRTZ'] =      data['QRTZ']
    outstr['THAR'] =      data['THAR']
    outstr['UNE'] =       data['UNE']
    outstr['FFS'] =       data['FFS']
    outstr['LN2LEVEL'] =  data['LN2LEVEL']
    outstr['DITHPIX'] =   data['DITHPIX']
    outstr['TRACEDIST'] = data['TRACEDIST']
    outstr['MED'] =       data['MED']

    return outstr

''' GETSCISTRUCT: put SDSS-IV and SDSS-V apPlateSum files in structure '''
def getSciStruct(data=None):
    cols = data.columns.names

    dt = np.dtype([('TELESCOPE', str, 6),
                   ('PLATE',     np.int32),
                   ('NREADS',    np.int32),
                   ('DATEOBS',   str, 30),
                   ('EXPTIME',   np.int32),
                   ('SECZ',      np.float64),
                   ('HA',        np.float64),
                   ('DESIGN_HA', np.float64, 3),
                   ('SEEING',    np.float64),
                   ('FWHM',      np.float64),
                   ('GDRMS',     np.float64),
                   ('CART',      str, 5),
                   ('PLUGID',    str, 30),
                   ('DITHER',    np.float64),
                   ('MJD',       np.int32),
                   ('IM',        np.int32),
                   ('ZERO',      np.float64),
                   ('ZERORMS',   np.float64),
                   ('ZERONORM',  np.float64),
                   ('SKY',       np.float64, 3),
                   ('SN',        np.float64, 3),
                   ('SNC',       np.float64, 3),
                   #('SNT',       np.float64, 3),
                   ('ALTSN',     np.float64, 3),
                   ('NSN',       np.int32),
                   ('SNRATIO',   np.float64),
                   ('MOONDIST',  np.float64),
                   ('MOONPHASE', np.float64),
                   ('TELLFIT',   np.float64, (3,6))])

    outstr = np.zeros(len(data['PLATE']), dtype=dt)

    outstr['TELESCOPE'] = data['TELESCOPE']
    outstr['PLATE'] =     data['PLATE']
    outstr['NREADS'] =    data['NREADS']
    outstr['DATEOBS'] =   data['DATEOBS']
    if 'EXPTIME' in cols: outstr['EXPTIME'] =   data['EXPTIME']
    outstr['SECZ'] =      data['SECZ']
    outstr['HA'] =        data['HA']
    outstr['DESIGN_HA'] = data['DESIGN_HA']
    outstr['SEEING'] =    data['SEEING']
    outstr['FWHM'] =      data['FWHM']
    outstr['GDRMS'] =     data['GDRMS']
    outstr['CART'] =      np.array(data['CART']).astype(str)
    outstr['PLUGID'] =    data['PLUGID']
    outstr['DITHER'] =    data['DITHER']
    outstr['MJD'] =       data['MJD']
    outstr['IM'] =        data['IM']
    outstr['ZERO'] =      data['ZERO']
    outstr['ZERORMS'] =   data['ZERORMS']
    outstr['ZERONORM'] =  data['ZERONORM']
    outstr['SKY'] =       data['SKY']
    outstr['SN'] =        data['SN']
    outstr['SNC'] =       data['SNC']
    outstr['ALTSN'] =     data['ALTSN']
    outstr['NSN'] =       data['NSN']
    outstr['SNRATIO'] =   data['SNRATIO']
    outstr['MOONDIST'] =  data['MOONDIST']
    outstr['MOONPHASE'] = data['MOONPHASE']
    outstr['TELLFIT'] =   data['TELLFIT']

    return outstr

''' GETSNRSTRUCT: tabule SDSS-IV and SDSS-V S/N data, exposure-by-exposure and fiber-by-fiber '''
def getSnrStruct(instrument=None, plsum=None):
    #magbins = np.array([7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5])
    magrad = 0.2
    magmin = 7.0
    magmax = 13.4
    magbins = np.arange(magmin, magmax, magrad*2)
#array([ 7. ,  7.4,  7.8,  8.2,  8.6,  9. ,  9.4,  9.8, 10.2, 10.6, 11. , 11.4, 11.8, 12.2, 12.6, 13. ])
    nmagbins = len(magbins)

    hdul = fits.open(plsum)
    data1 = hdul[1].data
    data2 = hdul[2].data
    nexp = len(data1['IM'])
    cols = data1.columns.names
    field = plsum.split(data1['TELESCOPE'][0] + '/')[1].split('/')[0]
    fiberid = data2['FIBERID']
    hdul.close()

    dt = np.dtype([('SUMFILE',   str, 30),
                   ('IM',        np.int32),
                   ('TELESCOPE', str, 6),
                   ('FIELD',     str, 30),
                   ('PLATE',     np.int32),
                   ('MJD',       np.int32),
                   ('JD',        np.float64),
                   ('DATEOBS',   str, 30),
                   ('NREADS',    np.int32),
                   ('EXPTIME',   np.float64),
                   ('DITHER',    np.float64),
                   ('SECZ',      np.float64),
                   ('SEEING',    np.float64),
                   ('MOONDIST',  np.float64),
                   ('MOONPHASE', np.float64),
                   ('FWHM',      np.float64),
                   ('GDRMS',     np.float64),
                   ('ZERO',      np.float64),
                   ('ZERORMS',   np.float64),
                   ('ZERONORM',  np.float64),
                   ('SKY',       np.float64, 3),
                   ('SN',        np.float64, 3),
                   ('SNC',       np.float64, 3),
                   ('ALTSN',     np.float64, 3),
                   ('NSN',       np.int32),
                   ('SNRATIO',   np.float64),
                   #('APOGEE_ID', str, 300)
                   #('OBJTYPE',   str, 300)
                   ('HMAG',      np.float64, 300),
                   ('FIBERID',   np.int32, 300),
                   ('SNFIBER',   np.float64, (300, 3)),
                   ('SNBINS',    np.float64, (nmagbins, 3)),
                   ('MEDSNBINS', np.float64, (nmagbins, 3)),
                   ('ESNBINS',   np.float64, (nmagbins, 3)),
                   ('NSNBINS',   np.float64, nmagbins),
                   ('BINH',      np.float64, nmagbins)])

    outstr = np.zeros(nexp, dtype=dt)

    for iexp in range(nexp):
        tmp = Time(data1['DATEOBS'][iexp], format='fits')
        jd = tmp.jd - 2.4e6

        outstr['SUMFILE'][iexp]   = os.path.basename(plsum)
        outstr['IM'][iexp]        = data1['IM'][iexp]
        outstr['TELESCOPE'][iexp] = data1['TELESCOPE'][iexp]
        outstr['FIELD'][iexp]     = field
        outstr['PLATE'][iexp]     = data1['PLATE'][iexp]
        outstr['MJD'][iexp]       = data1['MJD'][iexp]
        outstr['DATEOBS'][iexp]   = data1['DATEOBS'][iexp]
        outstr['JD'][iexp]        = jd
        outstr['NREADS'][iexp] =    data1['NREADS'][iexp]
        if 'EXPTIME' in cols:
            outstr['EXPTIME'][iexp] =   data1['EXPTIME'][iexp]
        else:
            snfile = plsum.replace('apPlateSum', 'sn').replace('.fits', '.dat')
            if instrument == 'apogee-s': snfile = plsum.replace('asPlateSum', 'sn').replace('.fits', '.dat')
            if os.path.exists(snfile):
                snfile = ascii.read(snfile)
                g, = np.where(data1['IM'][iexp] == snfile['col1'])
                if len(g) > 0:
                    outstr['EXPTIME'][iexp] = float(snfile['col8'][g][0].split('\t')[0])
        outstr['SECZ'][iexp] =      data1['SECZ'][iexp]
        outstr['SEEING'][iexp] =    data1['SEEING'][iexp]
        outstr['MOONDIST'][iexp] =  data1['MOONDIST'][iexp]
        outstr['MOONPHASE'][iexp] = data1['MOONPHASE'][iexp]
        outstr['FWHM'][iexp] =      data1['FWHM'][iexp]
        outstr['GDRMS'][iexp] =     data1['GDRMS'][iexp]
        outstr['DITHER'][iexp] =    data1['DITHER'][iexp]
        outstr['ZERO'][iexp] =      data1['ZERO'][iexp]
        outstr['ZERORMS'][iexp] =   data1['ZERORMS'][iexp]
        outstr['ZERONORM'][iexp] =  data1['ZERONORM'][iexp]
        outstr['SKY'][iexp] =       data1['SKY'][iexp]
        outstr['SN'][iexp] =        data1['SN'][iexp]
        outstr['SNC'][iexp] =       data1['SNC'][iexp]
        outstr['ALTSN'][iexp]=      data1['ALTSN'][iexp]
        outstr['NSN'][iexp] =       data1['NSN'][iexp]
        outstr['SNRATIO'][iexp] =   data1['SNRATIO'][iexp]
        outstr['HMAG'][iexp, fiberid-1] = data2['HMAG']
        outstr['FIBERID'][iexp, fiberid-1] = data2['FIBERID']
        outstr['SNFIBER'][iexp, fiberid-1] =   data2['SN'][:, :, iexp]
        jj=0
        for magbin in magbins:
            g, = np.where((data2['HMAG'] >= magbin-magrad) & (data2['HMAG'] < magbin+magrad))
            if len(g) > 1:
                #print(str("%.3f" % round(np.mean(data2['HMAG'][g]),3)).rjust(6) + '  ' + str(len(g)).rjust(3) + '  ' + str(int(round(np.nanmean(data2['SN'][g, 0, iexp])))) + '  ' + str(int(round(np.nanmean(data2['SN'][g, 1, iexp])))) + '  ' + str(int(round(np.nanmean(data2['SN'][g, 2, iexp])))))
                snvals = data2['SN'][g, :, iexp]
                hmags = data2['HMAG'][g]
                msnvals = np.nanmean(snvals, axis=1)
                # Reject points below 1 sigma from median
                medsn = np.nanmedian(msnvals)
                sigsn = np.nanstd(msnvals)
                dif = msnvals - medsn
                mdif = medsn - sigsn
                g, = np.where(dif > -sigsn)
                if len(g) > 1:
                    outstr['SNBINS'][iexp,jj,:] = np.nanmean(snvals[g], axis=0)
                    outstr['MEDSNBINS'][iexp,jj,:] = np.nanmedian(snvals[g], axis=0)
                    outstr['ESNBINS'][iexp,jj,:] = np.nanstd(snvals[g], axis=0)
                    outstr['NSNBINS'][iexp,jj] = len(g)
                    outstr['BINH'] = np.nanmean(hmags)
            jj+=1

    return outstr

###########################################################################
def linefit(x, slope, yint):
    return x*slope + yint

#            mjdmean = np.zeros((nmjd, nchips))
#           mjdsig  = np.zeros((nmjd, nchips))
#            jdmean = np.zeros(nmjd)
#            for i in range(nmjd):
#                gd, = np.where(allsnrg['MJD'] == umjd[i])
#                if len(gd) > 1:
#                    imean = np.nanmean(allsnrg['SNBINS'][:, snbin][gd], axis=0)
#                    isig = np.nanstd(allsnrg['SNBINS'][:, snbin][gd], axis=0)
#                    dif = allsnrg['SNBINS'][:, snbin][gd] - imean
#                    mdif = isig - imean
#                    gd1, = np.where((dif[:,0] > mdif[0]) & (dif[:,1] > mdif[1]) & (dif[:,1] > mdif[1]))
#                    mjdmean[i,:] = np.nanmean(allsnrg['SNBINS'][:, snbin][gd][gd1], axis=0)
#                    mjdsig[i,:] = np.nanstd(allsnrg['SNBINS'][:, snbin][gd][gd1], axis=0)
#                    jdmean[i] = np.nanmean(allsnrg['JD'][gd][gd1])



''' GETSNRSTRUCT2: tabulate SDSS-IV and SDSS-V S/N data, exposure-by-exposure and fiber-by-fiber '''
def getSnrStruct2(data1=None, data2=None, iexp=None, field=None, sumfile=None, plsum=None):
    #magbins = np.array([7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5])
    magrad = 0.2
    magmin = 7.0
    magmax = 13.4
    magbins = np.arange(magmin, magmax, magrad*2)
    #         0     1     2     3     4     5     6     7    8     9     10    11    12    13    14    15
    #array([ 7. ,  7.4,  7.8,  8.2,  8.6,  9. ,  9.4,  9.8, 10.2, 10.6, 11. , 11.4, 11.8, 12.2, 12.6, 13. ])
    nmagbins = len(magbins)

    fiberid = data2['FIBERID']
    cols = data1.columns.names

    dt = np.dtype([('SUMFILE',   str, 30),
                   ('IM',        np.int32),
                   ('TELESCOPE', str, 6),
                   ('FIELD',     str, 30),
                   ('PLATE',     np.int32),
                   ('MJD',       np.int32),
                   ('JD',        np.float64),
                   ('DATEOBS',   str, 30),
                   ('NREADS',    np.int32),
                   ('EXPTIME',   np.float64),
                   ('DITHER',    np.float64),
                   ('SECZ',      np.float64),
                   ('SEEING',    np.float64),
                   ('MOONDIST',  np.float64),
                   ('MOONPHASE', np.float64),
                   ('FWHM',      np.float64),
                   ('GDRMS',     np.float64),
                   ('ZERO',      np.float64),
                   ('ZERORMS',   np.float64),
                   ('ZERONORM',  np.float64),
                   ('SKY',       np.float64, 3),
                   ('SN',        np.float64, 3),
                   ('SNC',       np.float64, 3),
                   ('ALTSN',     np.float64, 3),
                   ('NSN',       np.int32),
                   ('SNRATIO',   np.float64),
                   #('APOGEE_ID', str, 300)
                   #('OBJTYPE',   str, 300)
                   ('HMAG',      np.float64, 300),
                   ('FIBERID',   np.int32, 300),
                   ('SNFIBER',   np.float64, (300, 3)),
                   ('SNBINS',    np.float64, (nmagbins, 3)),
                   ('MEDSNBINS', np.float64, (nmagbins, 3)),
                   ('ESNBINS',   np.float64, (nmagbins, 3)),
                   ('NSNBINS',   np.float64, nmagbins),
                   ('BINH',      np.float64, nmagbins)])

    outstr = np.zeros(1, dtype=dt)

    tmp = Time(data1['DATEOBS'][iexp], format='fits')
    jd = tmp.jd - 2.4e6

    outstr['SUMFILE']   = sumfile
    outstr['IM']        = data1['IM'][iexp]
    outstr['TELESCOPE'] = data1['TELESCOPE'][iexp]
    outstr['FIELD']     = field
    outstr['PLATE']     = data1['PLATE'][iexp]
    outstr['MJD']       = data1['MJD'][iexp]
    outstr['DATEOBS']   = data1['DATEOBS'][iexp]
    outstr['JD']        = jd
    outstr['NREADS']    = data1['NREADS'][iexp]
    if 'EXPTIME' in cols:
        outstr['EXPTIME'] =   data1['EXPTIME'][iexp]
    elif plsum is not None:
        snfile = plsum.replace('apPlateSum', 'sn').replace('.fits', '.dat')
        if os.path.exists(snfile):
            snfile = ascii.read(snfile)
            g, = np.where(data1['IM'][iexp] == snfile['col1'])
            if len(g) > 0:
                outstr['EXPTIME'] = float(snfile['col8'][g][0].split('\t')[0])
    outstr['SECZ'] =      data1['SECZ'][iexp]
    outstr['SEEING'] =    data1['SEEING'][iexp]
    outstr['MOONDIST'] =  data1['MOONDIST'][iexp]
    outstr['MOONPHASE'] = data1['MOONPHASE'][iexp]
    outstr['FWHM'] =      data1['FWHM'][iexp]
    outstr['GDRMS'] =     data1['GDRMS'][iexp]
    outstr['DITHER'] =    data1['DITHER'][iexp]
    outstr['ZERO'] =      data1['ZERO'][iexp]
    outstr['ZERORMS'] =   data1['ZERORMS'][iexp]
    outstr['ZERONORM'] =  data1['ZERONORM'][iexp]
    outstr['SKY'] =       data1['SKY'][iexp]
    outstr['SN'] =        data1['SN'][iexp]
    outstr['SNC'] =       data1['SNC'][iexp]
    outstr['ALTSN'] =     data1['ALTSN'][iexp]
    outstr['NSN'] =       data1['NSN'][iexp]
    outstr['SNRATIO'] =   data1['SNRATIO'][iexp]
    outstr['HMAG'][0, fiberid-1] = data2['HMAG']
    outstr['FIBERID'][0, fiberid-1] = data2['FIBERID']
    outstr['SNFIBER'][0, fiberid-1, :] =   data2['SN'][:, iexp, :]
    for jj, magbin in enumerate(magbins):
        g, = np.where((data2['HMAG'] >= magbin-magrad) & (data2['HMAG'] < magbin+magrad) & (np.isnan(data2['HMAG']) == False))
        if len(g) > 1:
            snvals = data2['SN'][g, iexp, :]
            hmags = data2['HMAG'][g]
            try:
                msnvals = np.nanmean(snvals, axis=1)
                # Reject points below 1 sigma from median
                medsn = np.nanmedian(msnvals)
                sigsn = np.nanstd(msnvals)
                dif = msnvals - medsn
                mdif = medsn - sigsn
                g, = np.where(dif > -sigsn)
                if len(g) > 1:
                    #print(str("%.3f" % round(np.mean(data2['HMAG'][g]),3)).rjust(6) + '  ' + str(len(g)).rjust(3) + '  ' + str(int(round(np.nanmean(data2['SN'][g, iexp, 0])))) + '  ' + str(int(round(np.nanmean(data2['SN'][g, iexp, 1])))) + '  ' + str(int(round(np.nanmean(data2['SN'][g, iexp, 2])))))
                    outstr['SNBINS'][0][jj,:] = np.nanmean(snvals[g], axis=0)
                    outstr['MEDSNBINS'][0][jj,:] = np.nanmedian(snvals[g], axis=0)
                    outstr['ESNBINS'][0][jj,:] = np.nanstd(snvals[g], axis=0)
                    outstr['NSNBINS'][0][jj] = len(g)
                    outstr['BINH'][0][jj] = np.nanmean(hmags)
            except:
                continue

    return outstr
