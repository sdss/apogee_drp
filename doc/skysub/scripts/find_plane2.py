import os,glob,re,numpy as np
from pydl.pydlutils.yanny import yanny
from astropy.coordinates import SkyCoord; import astropy.units as u
R=os.environ['APOGEE_REDUX']+'/daily/visit'; S=os.environ['SDSSCORE_DIR']
def cspath(obs,c):
    c=int(c)
    if c>=10000000: return f'{S}/{obs}/summary_files/{c//1000:05d}XXX/{c//100:06d}XX/confSummary-{c}.par'
    return f'{S}/{obs}/summary_files/{c//1000:03d}XXX/{c//100:04d}XX/confSummary-{c}.par'
res=[]
for tel,obs in [('apo25m','apo'),('lco25m','lco')]:
    for fld in os.listdir(f'{R}/{tel}'):
        if not fld.isdigit(): continue
        cdirs=sorted(glob.glob(f'{R}/{tel}/{fld}/[0-9]*'))
        if not cdirs: continue
        # field centre from the first config with a confSummary
        for cdir in cdirs[:1]:
            f=cspath(obs,os.path.basename(cdir))
            if not os.path.exists(f): continue
            y=yanny(f); g=SkyCoord(float(y['raCen'])*u.deg,float(y['decCen'])*u.deg).galactic
            if abs(g.b.deg)>4: continue
            for cd in cdirs:
                cfg=os.path.basename(cd); f=cspath(obs,cfg)
                if not os.path.exists(f): continue
                t=yanny(f)['FIBERMAP']
                ft=np.char.strip(np.asarray(t['fiberType']).astype(str)); cat=np.char.strip(np.asarray(t['category']).astype(str))
                a=(ft=='APOGEE')&(np.asarray(t['fiberId'])>0)
                n=int(np.sum(a&(np.char.startswith(cat,'sky')|(np.asarray(t['assigned'])==0))))
                for m in glob.glob(cd+'/[0-9]*'):
                    if glob.glob(m+'/a?Cframe-a-*.fits'):
                        res.append((tel,fld,cfg,os.path.basename(m),n,round(g.l.deg,1),round(g.b.deg,2)))
import pickle; pickle.dump(res,open('plane_visits.pkl','wb'))
print(len(res),'visits at |b|<4')
for tel in ['apo25m','lco25m']:
    r=[x for x in res if x[0]==tel]
    inner=[x for x in r if x[5]<40 or x[5]>320]
    print(tel,len(r),'visits,',len(inner),'inner (l<40 or >320)')
    for x in sorted(inner,key=lambda x:-x[4])[:12]: print('  ',x)
    for x in sorted([x for x in r if x not in inner],key=lambda x:-x[4])[:5]: print('  outer',x)
