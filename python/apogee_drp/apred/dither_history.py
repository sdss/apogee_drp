"""Collect the measured dither shifts from apPlate files over time.

Run from a reduction's ``visit/<telescope>`` directory::

    python -m apogee_drp.apred.dither_history

It reads the ``RELSHIFT`` column of HDU 14 in every
``*/*/5[789]????/apPlate-a*.fits`` file below the current directory, plots the
shifts against the visit mid-point JD (``JD-MID``) and writes them to
``dither.dat`` (two columns: JD, shift).

Formerly ``apogee_drp/apred/shift.py``.  The code used to run as soon as the
module was imported; it is now wrapped in :func:`main` without other changes.
"""

import glob
from astropy.io import fits
import pdb
import matplotlib.pyplot as plt
import numpy as np


def main():
    files=glob.glob('*/*/5[789]??[0-9]/apPlate-a*.fits')
    mjd=[]
    dith=[]
    print(len(files))
    #pdb.set_trace()
    for ifile,file in enumerate(files) :
        print(ifile,file)
        try:
            a=fits.open(file)
            for shift in a[14].data['RELSHIFT'] :
                mjd.append(a[0].header['JD-MID'])
                dith.append(shift)
        except : pass
    plt.scatter(mjd,dith,marker='o',color='r',s=10)
    np.savetxt('dither.dat',np.vstack([mjd,dith]).T)

    #pdb.set_trace()


if __name__ == '__main__':
    main()
