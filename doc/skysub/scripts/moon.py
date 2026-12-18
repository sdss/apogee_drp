import sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import get_body, get_sun, EarthLocation, AltAz, SkyCoord
import astropy.units as u
R=os.environ['APOGEE_REDUX']+'/daily/exposures/'
loc={'apogee-n':EarthLocation.of_site('apo'),'apogee-s':EarthLocation.of_site('lco')}
def info(inst,mjd,fr):
    pre='ap' if inst=='apogee-n' else 'as'
    h=fits.getheader(f'{R}{inst}/{mjd}/{pre}1D-a-{fr}.fits')
    t=Time(h['DATE-OBS'])+h.get('EXPTIME',0)/2*u.s
    L=loc[inst]; aa=AltAz(obstime=t,location=L)
    m=get_body('moon',t,L); s=get_body('sun',t,L)
    elong=s.separation(m).deg; illum=(1-np.cos(np.radians(elong)))/2
    try: tgt=SkyCoord(h['RA']*u.deg,h['DEC']*u.deg); sep=tgt.separation(m).deg
    except Exception: sep=np.nan
    return dict(t=t.isot[:16],illum=illum,malt=m.transform_to(aa).alt.deg,sep=sep,cfg=h.get('CONFIGID'),ft=h.get('FIELDID',h.get('PLATEID')),exptype=h.get('EXPTYPE',h.get('IMAGETYP')),texp=h.get('EXPTIME'))
if __name__=='__main__':
    for a in sys.argv[1:]:
        inst,mjd,fr=a.split(':'); print(a, info(inst,mjd,fr))
