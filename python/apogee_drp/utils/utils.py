from astropy.time import Time
import numpy as np
import os
from scipy.ndimage import median_filter,generic_filter
from pathlib import Path
import subprocess


def getmjd5(dateobs):
    """ Convert a DATE-OBS string to 5-digit MJD number."""
    t = Time(dateobs)
    mjd = t.mjd
    # The Julian day starts at NOON, while MJD starts at midnight
    # For SDSS MJD we add 0.3 days
    mjd += 0.3
    # Truncate for MJD5 number
    mjd5 = int(mjd)
    return mjd5

def writelog(logfile,line):
    """ Append lines to a logfile."""
    # Convert to list
    if type(line) is list:
        lines = line
    elif type(line) is str:
        lines = [line]
    else:
        lines = [str(line)]
    # Make sure each line ends in newline
    lines = [l+'\n' if l.endswith('\n')==False else l for l in lines]
    # Append to the file
    with open(logfile,'a') as f:
        f.writelines(lines)

def localdir():
    """ Get local APOGEE directory."""
    local = os.environ['APOGEE_LOCALDIR']
    if local=='':
        return None
    else:
        return local+'/'

def smooth(y, box_pts,boundary='wrap'):
    """ Boxcar smooth a 1-D or 2-D array."""
    if y.ndim==1:
        kernel = np.ones(box_pts)/box_pts
        y_smooth = np.convolve(y, kernel, mode='same')
    else:
        if np.array(box_pts).size == 0:
            kernel = np.ones([box_pts,box_pts])/box_pts**2
        elif np.array(box_pts).size == 1:
            kernel = np.ones([box_pts[0],box_pts[0]])/box_pts[0]**2	   
        else:
            kernel = np.ones(box_pts)/(box_pts[0]*box_pts[1])
            
        # scipy.signal.convolve2d() does nothing if one of the dimensions
        #  has size=1
        if kernel.shape[0]>1 and kernel.shape[1]>1:
            from scipy.signal import convolve2d
            y_smooth = convolve2d(y,kernel,mode='same',boundary=boundary)
        else:
            width = np.max(np.array(box_pts))
            kernel1 = np.ones(width) / width
            def convfunc(arr1d):
                return np.convolve(arr1d, kernel1, mode='same')
            if kernel.shape[0]==1:
                y_smooth = np.apply_along_axis(convfunc, axis=1, arr=y)
            else:
                y_smooth = np.apply_along_axis(convfunc, axis=0, arr=y)
                
    return y_smooth

def nanmedfilt(x,size,mode='reflect',check=True):
    out = None
    if mode=='edgecopy':
        edgecopy = True
        mode = 'reflect'
    else:
        edgecopy = False
    # 1D median filtering with NaN rejection
    if check:  # check if there are any NaNs in the data
        if np.sum(~np.isfinite(x))==0:
            out = median_filter(x, size, mode=mode)
    # Use nan-median filter
    if out is None:
        out = generic_filter(x, np.nanmedian, size=size, mode=mode)
    # "edgecopy" mode
    if edgecopy:
        # Copy the last "good" median value for the last and first size/2 pixels
        out[:size//2] = out[size//2]
        out[-size//2:] = out[-size//2-1]
    return out


def software_version() -> str:
    """Return the APOGEE DRP Git commit."""

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / ".git").exists():
            try:
                completed = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                break
            commit = completed.stdout.strip()
            if commit:
                return commit
    try:
        from importlib.metadata import version

        return version("sdss-apogee-drp")
    except Exception:
        return "unknown"


def reduction_version() -> str:
    """Return the apogee_drp module version"""

    return (
        os.environ.get("APOGEE_DRP_VER")
        or os.environ.get("APRED")
	or "unknown"
    )
